"""Quick point-2 analysis on ami_array without a train-split ASR run.

Text models on Bob's ASR text are fitted on AMI *val* (C picked by speaker-grouped CV on val) and scored on
*test*. Manual-text models are fitted on manual train text (as in phase 1) and tested on manual and on ASR
test text. Late fusion (logistic stacking of the fine-tuned Smart Turn logit + the ASR text score) is fitted
on val with speaker-grouped out-of-fold text scores.

    uv run --no-sync python scripts/quick_fusion.py
Writes data/preds/fu_q_*__ami_array.parquet, data/fusion/manifest_ami_array.parquet and
runs/fusion/quick_ami_array.json.
"""

from __future__ import annotations

import json

import jiwer
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from turntaking import fusion as FU
from turntaking.manifest import ROOT, drop_leak, group_column, load_manifest

SRC = "ami_array"
CS = (0.03, 0.1, 0.3, 1.0, 3.0)


def norm(s: pd.Series) -> pd.Series:
    return (s.fillna("").str.lower().str.replace(r"[^a-z' ]", " ", regex=True)
            .str.replace(r"\s+", " ", regex=True).str.strip())


def grouped_c(texts, y, groups, punct):
    best = None
    for C in CS:
        oof = FU.oof_scores(texts, y, groups, punct, C)
        auc = roc_auc_score(y, oof)
        if best is None or auc > best[0]:
            best = (auc, C, oof)
    return best


def main() -> None:
    man = load_manifest(ROOT / "data" / "manifests" / f"{SRC}.parquet")
    asr = pd.read_parquet(ROOT / "data" / "asr" / f"{SRC}.parquet")[["id", "asr_text"]]
    df = drop_leak(man.merge(asr, on="id", how="left")).reset_index(drop=True)
    out = {}

    tr = df[df.split == "train"]
    va = df[(df.split == "val") & df.asr_text.notna()].reset_index(drop=True)
    te = df[(df.split == "test") & df.asr_text.notna()].reset_index(drop=True)
    pd.concat([va, te])[[c for c in man.columns]].to_parquet(
        ROOT / "data" / "fusion" / f"manifest_{SRC}.parquet", index=False)
    out["n"] = {"train_manual": len(tr), "val": len(va), "test": len(te)}

    # WER of Bob's STT on the test clips vs the manual turn text (the clip holds the last <=8 s, so this
    # overstates WER; the val-only window-aligned WER is in data/asr/wer_ami_array.json).
    out["wer_test_vs_turn_text"] = float(jiwer.wer(list(norm(te.text).replace("", "-")),
                                                   list(norm(te.asr_text).replace("", "-"))))

    preds = {}
    for punct, tag in ((False, "asr"), (True, "asrp")):
        auc, C, oof = grouped_c(va.asr_text.fillna(""), va.label.values, group_column(va), punct)
        sc = FU.TextScorer(punct, C).fit(va.asr_text.fillna(""), va.label.values)
        preds[f"{tag}_text"] = (va.id, oof, te.id, sc.predict(te.asr_text.fillna("")))
        out[f"{tag}_text_val_oof_auc"] = auc

    auc, C, sc = FU.fit_text_scorer(tr.text.fillna(""), tr.label.values, va.text.fillna(""), va.label.values, False)
    preds["manual_text"] = (va.id, sc.predict(va.text.fillna("")), te.id, sc.predict(te.text.fillna("")))
    preds["manual_text-asrtest"] = (va.id, sc.predict(va.asr_text.fillna("")), te.id, sc.predict(te.asr_text.fillna("")))

    ft = pd.read_parquet(ROOT / "data" / "preds" / f"smartturn_ft_main_s0__{SRC}.parquet").set_index("id").p_shift
    for tag in ("asrp_text",):
        vid, vs, tid, ts = preds[tag]
        Xv = np.c_[FU.logit(ft.loc[vid].values), FU.logit(np.clip(vs, 1e-4, 1 - 1e-4))]
        Xt = np.c_[FU.logit(ft.loc[tid].values), FU.logit(np.clip(ts, 1e-4, 1 - 1e-4))]
        lr = LogisticRegression(C=1.0).fit(Xv, va.label.values)
        preds[f"late_ft_{tag}"] = (vid, lr.predict_proba(Xv)[:, 1], tid, lr.predict_proba(Xt)[:, 1])
        out[f"late_ft_{tag}_coef"] = lr.coef_.ravel().tolist()

    for name, (vid, vs, tid, ts) in preds.items():
        p = pd.DataFrame({"id": pd.concat([pd.Series(vid), pd.Series(tid)]).values,
                          "p_shift": np.r_[vs, ts]})
        p.to_parquet(ROOT / "data" / "preds" / f"fu_q_{name}__{SRC}.parquet", index=False)
        out[f"{name}_test_auc"] = float(roc_auc_score(te.set_index("id").loc[tid].label, ts))
    (ROOT / "runs" / "fusion").mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / "fusion" / f"quick_{SRC}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
