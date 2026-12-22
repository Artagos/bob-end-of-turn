"""Shared helpers for the open-question analyses (scripts/qa_*.py). Read-only on data/; outputs go to runs/qa/."""
from __future__ import annotations

import numpy as np
import pandas as pd

from turntaking.eval import metrics as M
from turntaking.manifest import ROOT, drop_leak  # noqa: F401

GRID = list(range(700, 1501, 50))
OUT = ROOT / "runs" / "qa"
OUT.mkdir(parents=True, exist_ok=True)


def load(src: str, model: str) -> pd.DataFrame:
    man = pd.read_parquet(ROOT / "data" / "fusion" / f"manifest_{src}.parquet")
    p = pd.read_parquet(ROOT / "data" / "preds" / f"{model}__{src}.parquet")[["id", "p_shift"]]
    return drop_leak(man.merge(p, on="id"))


def pick(va: pd.DataFrame) -> tuple[float, float]:
    """Headline protocol on val: returns (theta, fallback)."""
    budget = M.timer(va, 700)["interruption_rate"]
    cands = []
    for f in GRID:
        th = M.theta_for_budget(va, f, budget)
        cands.append((M.policy(va, th, f)["latency_mean"], f, th))
    _, f, th = min(cands)
    return th, f


def saved(d: pd.DataFrame, th: float, f: float) -> dict:
    q = M.policy(d, th, f)
    q["timer_same"] = M.timer_latency_at(d, q["interruption_rate"])
    q["saved_ms"] = q["timer_same"] - q["latency_mean"]
    return q


def boot_saved(te: pd.DataFrame, th: float, f: float, groups: pd.Series, n: int = 1000, seed: int = 0):
    def stat(d):
        q = M.policy(d, th, f)
        return [q["latency_mean"], q["interruption_rate"], M.timer_latency_at(d, q["interruption_rate"]) - q["latency_mean"]]
    return M.bootstrap(te, stat, groups, n=n, seed=seed)


def headline(src: str, model: str, df: pd.DataFrame | None = None, boot: bool = True) -> dict:
    df = load(src, model) if df is None else df
    va, te = df[df.split == "val"], df[df.split == "test"]
    th, f = pick(va)
    r = saved(te, th, f)
    out = {"source": src, "model": model, "theta": th, "fallback_ms": f, "auc_test": M.safe_auc(te),
           "latency_mean": r["latency_mean"], "interruption_rate": r["interruption_rate"],
           "timer_same": r["timer_same"], "saved_ms": r["saved_ms"]}
    if boot:
        lo, hi = boot_saved(te, th, f, te["speaker"])
        out.update(lat_lo=lo[0], lat_hi=hi[0], int_lo=lo[1], int_hi=hi[1], saved_lo=lo[2], saved_hi=hi[2])
    return out
