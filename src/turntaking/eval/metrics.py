"""Metrics: classification (AUC, balanced accuracy, F1) and the operational policy from the README.

Policy at a pause: answer at the decision point (`decision_ms` after the pause onset) if p_shift >= θ,
otherwise keep waiting and answer when the silence reaches `fallback_ms`.

- latency (shifts): decision_ms if answered early, else fallback_ms.
- interruption (holds): answered early while pause_ms > decision_ms, or the fallback fired while
  pause_ms > fallback_ms. Holds with unknown pause_ms can't be scored and are left out (and counted).

A fixed timer of X ms is the same policy with p_shift = 0 everywhere and fallback_ms = X.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score

TIMERS_MS = (300, 500, 700, 1000, 1500, 2000)
FALLBACKS_MS = (700, 1500)


# ---------------------------------------------------------------- classification

def classification(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    both = len(np.unique(y)) == 2
    return {
        "n": len(y),
        "auc": roc_auc_score(y, p) if both else np.nan,
        "bal_acc": balanced_accuracy_score(y, pred) if both else np.nan,
        "f1_shift": f1_score(y, pred, zero_division=0),
        "brier": brier_score_loss(y, p) if both else np.nan,
        "threshold": threshold,
    }


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold that maximises balanced accuracy (pick it on val, apply it on test)."""
    cands = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
    scores = [balanced_accuracy_score(y, (p >= t).astype(int)) for t in cands]
    return float(cands[int(np.argmax(scores))])


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Mean predicted vs observed shift rate per probability bin (reliability diagram data)."""
    b = np.clip((np.asarray(p) * bins).astype(int), 0, bins - 1)
    df = pd.DataFrame({"bin": b, "p": p, "y": y})
    return df.groupby("bin").agg(n=("y", "size"), p_mean=("p", "mean"), shift_rate=("y", "mean")).reset_index()


# ---------------------------------------------------------------- operational policy

def policy(df: pd.DataFrame, theta: float, fallback_ms: float) -> dict:
    """Score one operating point. df needs p_shift, label, pause_ms, decision_ms."""
    now = df["p_shift"].to_numpy() >= theta
    dec = df["decision_ms"].to_numpy()
    shift = df["label"].to_numpy() == 1
    pause = df["pause_ms"].to_numpy()
    known = ~shift & ~np.isnan(pause)

    latency = np.where(now, dec, fallback_ms)[shift]
    interrupted = np.where(now, pause > dec, pause > fallback_ms)[known]
    return {
        "theta": theta,
        "fallback_ms": fallback_ms,
        "latency_mean": latency.mean() if len(latency) else np.nan,
        "latency_median": np.median(latency) if len(latency) else np.nan,
        "interruption_rate": interrupted.mean() if len(interrupted) else np.nan,
        # Share of ALL holds answered at the decision point: a lower bound on interruptions that works even
        # when pause_ms is unknown (Smart Turn).
        "early_answer_holds": now[~shift].mean() if (~shift).any() else np.nan,
        "n_shift": int(shift.sum()),
        "n_hold_scored": int(known.sum()),
        "n_hold_unknown": int((~shift & np.isnan(pause)).sum()),
    }


def thetas_for(p: np.ndarray, n: int = 200) -> np.ndarray:
    """θ values covering everything from "always answer now" (0) to "always wait" (>1)."""
    return np.unique(np.r_[0.0, np.quantile(p, np.linspace(0, 1, n)), 1.0 + 1e-9])


def curve(df: pd.DataFrame, fallback_ms: float, thetas: np.ndarray | None = None) -> pd.DataFrame:
    """Latency vs interruption over θ for one fallback."""
    thetas = thetas_for(df["p_shift"].to_numpy()) if thetas is None else thetas
    return pd.DataFrame([policy(df, t, fallback_ms) for t in thetas])


def timer(df: pd.DataFrame, timer_ms: float) -> dict:
    """Fixed silence timer: latency = timer on every shift; holds interrupted when pause_ms > timer."""
    out = policy(df.assign(p_shift=0.0), theta=1.0, fallback_ms=timer_ms)
    out.update(model=f"timer {int(timer_ms)} ms", theta=np.nan)
    return out


def timers(df: pd.DataFrame, timers_ms=TIMERS_MS) -> pd.DataFrame:
    return pd.DataFrame([timer(df, t) for t in timers_ms])


def theta_for_budget(df: pd.DataFrame, fallback_ms: float, max_interruptions: float) -> float:
    """Lowest-latency θ whose interruption rate stays within the budget (pick on val)."""
    c = curve(df, fallback_ms)
    ok = c[c["interruption_rate"] <= max_interruptions + 1e-12]
    if ok.empty:
        return 1.0 + 1e-9  # never answer early
    return float(ok.sort_values(["latency_mean", "theta"], ascending=[True, False]).iloc[0]["theta"])


# ---------------------------------------------------------------- uncertainty

def bootstrap(df: pd.DataFrame, stat, groups: pd.Series, n: int = 1000, seed: int = 0) -> np.ndarray:
    """95% percentile interval of stat(df) (a number or an array of numbers) when resampling whole groups
    (speakers or meetings) with replacement. Returns [[lo, ...], [hi, ...]]."""
    g = groups.to_numpy()
    rows_of = [np.flatnonzero(g == u) for u in pd.unique(g)]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(rows_of), len(rows_of))
        vals.append(np.atleast_1d(stat(df.iloc[np.concatenate([rows_of[i] for i in pick])])))
    return np.nanpercentile(np.array(vals, dtype=float), [2.5, 97.5], axis=0)


def safe_auc(df: pd.DataFrame) -> float:
    return roc_auc_score(df["label"], df["p_shift"]) if df["label"].nunique() == 2 else np.nan


def theta_for_latency(df: pd.DataFrame, fallback_ms: float, max_latency_ms: float) -> float:
    """Fewest-interruptions θ whose mean latency stays within the budget (pick on val)."""
    c = curve(df, fallback_ms)
    ok = c[c["latency_mean"] <= max_latency_ms + 1e-9]
    if ok.empty:
        return 0.0  # always answer at the decision point
    return float(ok.sort_values(["interruption_rate", "theta"], ascending=[True, False]).iloc[0]["theta"])


def timer_latency_at(df: pd.DataFrame, interruption_rate: float) -> float:
    """Latency of the fixed timer that interrupts as often (dense 50 ms timer grid, interpolated).

    Compare a model's latency with this: below it, the model beats a timer tuned to the same interruptions."""
    grid = timers(df, np.arange(200, 3001, 50))
    grid = grid.sort_values("interruption_rate")
    return float(np.interp(interruption_rate, grid["interruption_rate"], grid["fallback_ms"]))
