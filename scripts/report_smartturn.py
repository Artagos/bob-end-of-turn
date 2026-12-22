"""Tables for reports/smartturn.md: dataset facts and zero-shot Smart Turn metrics (printed as markdown).

    uv run python scripts/report_smartturn.py [--preds data/preds/smartturn_v3__smartturn.parquet ...]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from turntaking.manifest import load_manifest


def cls_metrics(g: pd.DataFrame) -> pd.Series:
    y, p = g["label"].to_numpy(), g["p_shift"].to_numpy()
    yhat = (p > 0.5).astype(int)
    return pd.Series({
        "n": len(g),
        "shift_rate": y.mean(),
        "acc": accuracy_score(y, yhat),
        "bal_acc": balanced_accuracy_score(y, yhat),
        "auc": roc_auc_score(y, p) if len(set(y)) == 2 else np.nan,
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1_shift": f1_score(y, yhat, zero_division=0),
    })


def md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """Minimal markdown table (no tabulate dependency)."""
    df = df.reset_index()
    df.columns = [" ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in df.columns]

    def cell(v) -> str:
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else (f"{v:.0f}" if float(v).is_integer() and abs(v) >= 10
                                          else format(v, floatfmt))
        return str(v)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "|".join(["---"] * len(df.columns)) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifests/smartturn.parquet")
    ap.add_argument("--preds", action="append", default=[])
    args = ap.parse_args()
    df = load_manifest(args.manifest)

    print("## Manifest\n")
    t = df.groupby("split").agg(n=("id", "size"), shift_rate=("label", "mean"),
                                hours=("duration_s", lambda s: s.sum() / 3600),
                                languages=("language", "nunique"))
    print(md(t, ".3f"), "\n")
    t = df[df.split != "test"].groupby(["split", "language"]).agg(n=("id", "size"), shift_rate=("label", "mean"))
    print(md(t), "\n")
    t = df.groupby(["hf_split", "dataset"]).agg(n=("id", "size"), shift_rate=("label", "mean"),
                                                 synthetic=("synthetic", "mean")).unstack(0)
    print(md(t, ".2f"), "\n")

    print("## Durations and trailing silence (ms, after truncation to 8 s)\n")
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    s = df.groupby(["hf_split", "label"])["trailing_silence_ms"].quantile(q).unstack()
    s["mean"] = df.groupby(["hf_split", "label"])["trailing_silence_ms"].mean()
    s["pct_lt_150ms"] = df.groupby(["hf_split", "label"])["trailing_silence_ms"].apply(lambda x: 100 * (x < 150).mean())
    s["pct_lt_200ms"] = df.groupby(["hf_split", "label"])["trailing_silence_ms"].apply(lambda x: 100 * (x < 200).mean())
    print(md(s, ".0f"), "\n")
    s = df.groupby("dataset")["trailing_silence_ms"].quantile(q).unstack()
    print(md(s, ".0f"), "\n")
    d = df.groupby("hf_split")["orig_duration_s"].describe(percentiles=[0.5, 0.95])
    d["pct_gt_8s"] = df.groupby("hf_split")["orig_duration_s"].apply(lambda x: 100 * (x > 8).mean())
    print(md(d, ".2f"), "\n")
    # leakage check: does trailing silence alone separate the labels?
    for sp, g in df.groupby("hf_split"):
        print(f"- {sp}: AUC of trailing_silence_ms alone for shift = "
              f"{roc_auc_score(g['label'], g['trailing_silence_ms']):.3f}; "
              f"AUC of clip duration = {roc_auc_score(g['label'], g['orig_duration_s']):.3f}")
    print()

    for path in args.preds:
        p = pd.read_parquet(path)
        m = df.merge(p, on="id", how="inner")
        print(f"## {path} ({len(p)} predictions, {len(m)} matched)\n")
        print(md(m.groupby("split").apply(cls_metrics, include_groups=False)), "\n")
        te = m[m.split == "test"]
        print(md(te.groupby("language").apply(cls_metrics, include_groups=False).sort_values("acc", ascending=False)),
              "\n")
        print(md(te.groupby("dataset").apply(cls_metrics, include_groups=False).sort_values("acc", ascending=False)),
              "\n")
        print(md(te.groupby("synthetic").apply(cls_metrics, include_groups=False)), "\n")
        bins = pd.cut(te["trailing_silence_ms"], [-1, 100, 200, 300, 500, 1000, 1e9])
        print(md(te.groupby(bins, observed=True).apply(cls_metrics, include_groups=False)), "\n")


if __name__ == "__main__":
    main()
