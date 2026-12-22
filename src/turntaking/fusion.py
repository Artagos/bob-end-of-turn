"""Fusion of sound + words (+ Smart Turn) for end-of-turn, and Bob's real timing for text-based decisions.

Pieces (scripts/train_fusion.py wires them):
- text_frame: the lexical text features of `turntaking.features` (+ Whisper punctuation at the end of the
  text when `punct=True`) for a column of texts;
- TextScorer: a text-only model (TF-IDF over words and end-anchored words + the lexical features, logistic
  regression); `oof_scores` gives out-of-fold scores on train (grouped by speaker) so a downstream model
  never sees in-sample text scores;
- grids + fit_best: LR / LightGBM with hyperparameters picked on val AUC (same grids as train_classical);
- late_fusion: logistic stacking of per-model scores on val, grouped CV on val for honest val scores;
- staged_policy / pick_thetas: the operational policy when each stage decides at its own time (audio at
  the 200 ms decision point, text only once speech-to-text is done: 300 ms + STT time).
"""

from __future__ import annotations

import itertools
import re

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from turntaking import features as F
from turntaking.asr import strip_punct

LEX_FEATURES = [f for f in F.MODEL_TEXT_FEATURES if f != "ends_qmark"]  # ends_qmark is a punctuation feature
PUNCT_FEATURES = ["ends_qmark", "ends_period", "ends_comma", "ends_exclaim", "ends_ellipsis", "ends_nopunct",
                  "n_sentences"]
ASR_META = ["asr_avg_logprob", "asr_no_speech_prob"]


def punct_features(text: str) -> dict:
    t = (text or "").rstrip()
    if not t:
        return dict.fromkeys(PUNCT_FEATURES, np.nan)
    return {
        "ends_qmark": float(t.endswith("?")),
        "ends_period": float(t.endswith(".") and not t.endswith("...")),
        "ends_comma": float(t.endswith(",")),
        "ends_exclaim": float(t.endswith("!")),
        "ends_ellipsis": float(t.endswith("...") or t.endswith("…")),
        "ends_nopunct": float(t[-1].isalnum()),
        "n_sentences": float(len(re.findall(r"[.?!]+(?:\s|$)", t))),
    }


def text_frame(texts: pd.Series, punct: bool) -> pd.DataFrame:
    """Lexical features (no punctuation) and, if punct, the end-punctuation features of each text."""
    rows = []
    for t in texts.fillna("").astype(str):
        lex = F.text_features(strip_punct(t))
        row = {k: lex[k] for k in LEX_FEATURES}
        if punct:
            row |= punct_features(t)
        rows.append(row)
    return pd.DataFrame(rows, index=texts.index)


def text_tokens(text: str, punct: bool) -> str:
    """Lower-case words (+ '?', '.', ',' tokens if punct) and markers for the last two words / bigram."""
    t = (text or "").lower()
    if punct:
        t = re.sub(r"([?.,!])", r" \1 ", t)
        toks = re.findall(r"[a-z']+|[?.,!]", t)
    else:
        toks = re.findall(r"[a-z']+", t)
    toks = toks[-30:]
    if not toks:
        return "__empty__"
    words = [w for w in toks if w[0].isalpha() or w[0] == "'"]
    end = [f"__end1_{toks[-1]}"]
    if len(toks) >= 2:
        end += [f"__end2_{toks[-2]}", f"__endbi_{toks[-2]}_{toks[-1]}"]
    if words:
        end.append(f"__lastword_{words[-1]}")
    return " ".join(toks + end)


class TextScorer:
    """Text-only model: TF-IDF (1-2 grams + end markers) and lexical features -> logistic regression."""

    def __init__(self, punct: bool = False, C: float = 1.0) -> None:
        self.punct, self.C = punct, C

    def _frame(self, texts: pd.Series) -> pd.DataFrame:
        texts = texts.fillna("").astype(str).reset_index(drop=True)
        df = text_frame(texts, self.punct)
        df["_tokens"] = [text_tokens(t, self.punct) for t in texts]
        return df

    def fit(self, texts: pd.Series, y) -> "TextScorer":
        df = self._frame(texts)
        num = [c for c in df.columns if c != "_tokens"]
        self.model = make_pipeline(
            ColumnTransformer([
                ("tfidf", TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                          lowercase=False), "_tokens"),
                ("num", make_pipeline(SimpleImputer(strategy="constant", fill_value=0, add_indicator=True),
                                      StandardScaler()), num),
            ], sparse_threshold=1.0),
            LogisticRegression(alpha=1 / self.C, max_iter=3000),
        )
        self.model.fit(df, np.asarray(y))
        return self

    def predict(self, texts: pd.Series) -> np.ndarray:
        return self.model.predict_proba(self._frame(texts))[:, 1]


def fit_text_scorer(tr_text, ytr, va_text, yva, punct: bool, Cs=(0.03, 0.1, 0.3, 1.0, 3.0)):
    """Pick C on val AUC. Returns (val_auc, C, fitted scorer)."""
    best = None
    for C in Cs:
        s = TextScorer(punct, C).fit(tr_text, ytr)
        auc = roc_auc_score(yva, s.predict(va_text))
        if best is None or auc > best[0]:
            best = (auc, C, s)
    return best


def oof_scores(texts: pd.Series, y, groups, punct: bool, C: float, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold text scores on the training rows (folds grouped by speaker)."""
    texts = texts.reset_index(drop=True)
    y, groups = np.asarray(y), np.asarray(groups)
    out = np.full(len(texts), np.nan)
    for tr, te in GroupKFold(n_splits=min(n_splits, len(np.unique(groups)))).split(texts, y, groups):
        out[te] = TextScorer(punct, C).fit(texts.iloc[tr], y[tr]).predict(texts.iloc[te])
    return out


def logit(p, eps: float = 1e-4) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------- tabular models (as train_classical)

def lr_grid():
    for alpha in (10000.0, 3000.0, 1000.0, 300.0, 100.0, 10.0, 1.0):  # wider than train_classical: fewer rows
        yield {"alpha": alpha}, make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                              StandardScaler(), LogisticRegression(alpha=alpha, max_iter=3000))


def lgbm_grid(jobs: int):
    for leaves, min_child in itertools.product((15, 63), (20, 100)):
        yield ({"num_leaves": leaves, "min_child_samples": min_child},
               lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=leaves,
                                  min_child_samples=min_child, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, n_jobs=jobs, random_state=0, verbose=-1))


def fit_best(grid, Xtr, ytr, Xva, yva):
    """Fit every grid point, keep the best val AUC: (auc, params, model)."""
    best = None
    for params, model in grid:
        if isinstance(model, lgb.LGBMClassifier):
            model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="auc",
                      callbacks=[lgb.early_stopping(100, verbose=False)])
            params = params | {"n_estimators": int(model.best_iteration_ or model.n_estimators)}
        else:
            model.fit(Xtr, ytr)
        auc = roc_auc_score(yva, model.predict_proba(Xva)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, params, model)
    return best


# ---------------------------------------------------------------- late fusion

def late_fusion(val_scores: pd.DataFrame, yva, groups_va, test_scores: pd.DataFrame, C: float = 1.0,
                n_splits: int = 5) -> tuple[np.ndarray, np.ndarray, LogisticRegression]:
    """Stack per-model probabilities (as logits) with a logistic regression fitted on val.

    Returns (out-of-fold val predictions from grouped CV on val, test predictions of the model fitted on
    all of val, that model). The OOF val predictions are what the evaluation uses to pick θ."""
    Xv, Xt = logit(val_scores.to_numpy()), logit(test_scores.to_numpy())
    yva, groups_va = np.asarray(yva), np.asarray(groups_va)
    oof = np.full(len(Xv), np.nan)
    k = min(n_splits, len(np.unique(groups_va)))
    for tr, te in GroupKFold(n_splits=k).split(Xv, yva, groups_va):
        m = LogisticRegression(alpha=1 / C, max_iter=2000).fit(Xv[tr], yva[tr])
        oof[te] = m.predict_proba(Xv[te])[:, 1]
    full = LogisticRegression(alpha=1 / C, max_iter=2000).fit(Xv, yva)
    return oof, full.predict_proba(Xt)[:, 1], full


# ---------------------------------------------------------------- operational policy with per-stage timing

def staged_policy(df: pd.DataFrame, stages: list[tuple[str, float, str | float]], fallback_ms: float) -> dict:
    """Answer at the first stage whose score clears its θ, else at the fallback.

    stages: (score column, θ, decision time: column name or ms). A stage only counts if its decision time
    is before the fallback. Interruption: a hold answered while its pause is still going on (pause_ms >
    answer time). A hold that resumes before a stage's decision time never reaches that stage."""
    shift = df["label"].to_numpy() == 1
    pause = df["pause_ms"].to_numpy(dtype=float)
    n = len(df)
    answer = np.full(n, float(fallback_ms))
    decided = np.zeros(n, dtype=bool)
    for col, theta, when in stages:
        t = df[when].to_numpy(dtype=float) if isinstance(when, str) else np.full(n, float(when))
        fire = ~decided & (df[col].to_numpy(dtype=float) >= theta) & (t < fallback_ms)
        answer = np.where(fire, t, answer)
        decided |= fire
    known = ~shift & ~np.isnan(pause)
    lat = answer[shift]
    return {"latency_mean": lat.mean() if len(lat) else np.nan,
            "latency_median": np.median(lat) if len(lat) else np.nan,
            "interruption_rate": (pause > answer)[known].mean() if known.any() else np.nan,
            "early_share_shifts": (answer < fallback_ms)[shift].mean() if shift.any() else np.nan}


def pick_thetas(val: pd.DataFrame, stage_defs: list[tuple[str, str | float]], fallback_ms: float,
                max_interruptions: float, n_grid: int = 40) -> list[float]:
    """Lowest val latency with interruptions <= budget, over a quantile grid of θ per stage."""
    grids = []
    for col, _ in stage_defs:
        q = np.unique(np.quantile(val[col].to_numpy(dtype=float), np.linspace(0, 1, n_grid)))
        grids.append(np.r_[q, 1.0 + 1e-9])
    best = None
    for thetas in itertools.product(*grids):
        r = staged_policy(val, [(c, th, w) for (c, w), th in zip(stage_defs, thetas)], fallback_ms)
        if r["interruption_rate"] <= max_interruptions + 1e-12:
            key = (r["latency_mean"], -r["interruption_rate"])
            if best is None or key < best[0]:
                best = (key, list(thetas))
    return best[1] if best else [1.0 + 1e-9] * len(stage_defs)
