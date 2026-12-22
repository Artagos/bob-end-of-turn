"""QA: does fine-tuned Smart Turn's p_shift track the clip-cut artifact (trailing silence) beyond the label?

Uses the report's own predictions (data/preds/smartturn_ft_main_s0__<src>.parquet) and the cached
`trail_sil_ms` (data/features/<src>.parquet: clip end minus the end of speech by a crude energy VAD,
the feature that was dropped as a leak). AMI test split, leak filter as in the report.

    uv run --no-sync python scripts/qa_leak_probe.py      # -> runs/qa/bob_vad/leak_probe.md
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from turntaking.manifest import ROOT, drop_leak

OUT = ROOT / "runs/qa/bob_vad"


def md(df: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    cells = lambda v: fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(cells(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load(src: str) -> pd.DataFrame:
    man = pd.read_parquet(ROOT / f"data/fusion/manifest_{src}.parquet")
    p = pd.read_parquet(ROOT / f"data/preds/smartturn_ft_main_s0__{src}.parquet")
    f = pd.read_parquet(ROOT / f"data/features/{src}.parquet")[["id", "trail_sil_ms"]]
    df = drop_leak(man.merge(p, on="id").merge(f, on="id"))
    return df.dropna(subset=["trail_sil_ms"])


def main() -> None:
    rows, strata = [], []
    for src in ("ami_headset", "ami_headset_bobsim"):
        df = load(src)
        va, te = df[df.split == "val"], df[df.split == "test"]
        y, p, ts = te.label.to_numpy(), te.p_shift.to_numpy(), te.trail_sil_ms.to_numpy()
        # model on [logit p] vs [logit p, trail_sil], fit on val, AUC on test
        Xv = np.c_[logit(va.p_shift), va.trail_sil_ms / 100]
        Xt = np.c_[logit(p), ts / 100]
        lr = LogisticRegression().fit(Xv, va.label)
        # p_shift with the part explained by trailing silence removed (linear, on test itself)
        b = np.polyfit(ts, logit(p), 1)
        resid = logit(p) - np.polyval(b, ts)
        rows.append({
            "source": src, "test pauses": len(te), "shift %": 100 * y.mean(),
            "AUC trail_sil alone": roc_auc_score(y, ts),
            "AUC p_shift": roc_auc_score(y, p),
            "AUC p_shift + trail_sil (LR fit on val)": roc_auc_score(y, lr.decision_function(Xt)),
            "AUC p_shift residualised on trail_sil": roc_auc_score(y, resid),
            "spearman(p, trail_sil) holds": spearmanr(p[y == 0], ts[y == 0])[0],
            "spearman(p, trail_sil) shifts": spearmanr(p[y == 1], ts[y == 1])[0],
            "spearman(p, trail_sil) all": spearmanr(p, ts)[0],
            "trail_sil median ms holds": np.median(ts[y == 0]), "trail_sil median ms shifts": np.median(ts[y == 1]),
        })
        q = pd.qcut(te.trail_sil_ms, 4, duplicates="drop")
        for k, g in te.groupby(q, observed=True):
            if g.label.nunique() == 2:
                strata.append({"source": src, "trail_sil quartile (ms)": str(k), "n": len(g),
                               "shift %": 100 * g.label.mean(), "AUC p_shift within quartile": roc_auc_score(g.label, g.p_shift),
                               "mean p holds": g[g.label == 0].p_shift.mean(), "mean p shifts": g[g.label == 1].p_shift.mean()})
    a, s = pd.DataFrame(rows), pd.DataFrame(strata)
    OUT.mkdir(parents=True, exist_ok=True)
    a.to_csv(OUT / "leak_probe.csv", index=False)
    s.to_csv(OUT / "leak_probe_strata.csv", index=False)
    txt = "## Trailing-silence probe (report predictions, AMI test, leak filter)\n\n" + md(a.set_index("source").T.reset_index().rename(columns={"index": "quantity"})) + \
        "\n\nAUC within trailing-silence quartiles:\n\n" + md(s) + "\n"
    (OUT / "leak_probe.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
