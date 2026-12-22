"""Sound + words (+ Smart Turn): text models on Bob's ASR text, early and late fusion. One source at a time.

    R="systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 taskset -c 10-15 uv run"
    $R python scripts/train_fusion.py --source ami_array --source ami_headset --source ami_headset_bobsim

Inputs per source: manifest, audio features (data/features/<source>.parquet, computed if missing), ASR cache
(data/asr/<source>.parquet, scripts/run_asr.py), the manual words inside the clip window
(data/asr/winref_<source>.parquet, from run_asr.py --wer), Smart Turn v3 zero-shot probabilities
(data/preds/smartturn_v3__<source>.parquet for val/test + data/fusion/smartturn_v3_train__<source>.parquet for
train) and, when data/preds/smartturn_ft.done exists, the fine-tuned Smart Turn (--ft-model, val/test only:
used in late fusion only).

Text views (each gives lexical features + an out-of-fold text-model score, see turntaking.fusion):
  manual   the manifest text (AMI manual transcript, turn so far, may start before the 8 s clip)
  manualw  the speaker's manual words inside the 8 s clip window (what a perfect ASR of the clip would give)
  asr      Whisper text, punctuation removed
  asrp     Whisper text with its punctuation (Bob sees it: it comes from the audio, not from a transcriber)

ASR budget: val/test of ami_headset* are random subsets and only ami_array has train ASR (a 1200-clip subset);
--train-asr-from ami_array gives the other sources' train rows the ami_array transcript of the same pause
(same example, far-field microphone). Every model of a source trains on the train rows with ASR text and is
evaluated on the val/test rows with ASR text: data/fusion/manifest_<source>.parquet is that eval manifest.
`mfull` = a manual-text model trained on all train rows (manual text is free), applied to manual text and,
as `-asrtest`, to Bob's ASR text.

Writes data/preds/fu_<model>__<source>.parquet (val + test rows), runs/fusion/<source>/summary.json and
importance_*.csv. --drop-leak behaviour as train_classical (always on here).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from turntaking import asr
from turntaking import features as F
from turntaking import fusion as FU
from turntaking.manifest import ROOT, drop_leak, group_column, load_manifest

VIEWS = {"manual": ("text", False), "manualw": ("win_ref", False), "asr": ("asr_text", False),
         "asrp": ("asr_text", True)}


def load_source(src: str, workers: int, ft_model: str | None, train_asr_from: str | None = None) -> pd.DataFrame:
    man = load_manifest(ROOT / "data" / "manifests" / f"{src}.parquet")
    feats = F.build(man, F.feature_path(src), workers)
    df = man.merge(feats[["id"] + F.MODEL_AUDIO_FEATURES], on="id", how="left")
    a = asr.load_cache(asr.asr_path(src)).rename(columns={
        "avg_logprob": "asr_avg_logprob", "no_speech_prob": "asr_no_speech_prob", "seconds": "asr_seconds",
        "n_tokens": "asr_n_tokens"})
    df = df.merge(a, on="id", how="left")
    win = asr.asr_path(src).with_name(f"winref_{src}.parquet")
    df = df.merge(pd.read_parquet(win), on="id", how="left") if win.exists() else df.assign(win_ref=np.nan)
    df["win_ref"] = df["win_ref"].astype(object)
    df["asr_from"] = np.where(df["asr_text"].notna(), src, "")
    if train_asr_from and train_asr_from != src:
        key = df["id"].str.split(":").str[-1]
        b = asr.load_cache(asr.asr_path(train_asr_from)).set_index("id")
        bkey = pd.Series(b.index, index=b.index).str.split(":").str[-1]
        b = b.set_axis(bkey.to_numpy())
        bw = asr.asr_path(train_asr_from).with_name(f"winref_{train_asr_from}.parquet")
        bw = pd.read_parquet(bw).assign(k=lambda d: d["id"].str.split(":").str[-1]).set_index("k")["win_ref"] \
            if bw.exists() else pd.Series(dtype=object)
        fill = (df["split"] == "train") & df["asr_text"].isna() & key.isin(b.index)
        for c_from, c_to in [("asr_text", "asr_text"), ("avg_logprob", "asr_avg_logprob"),
                             ("no_speech_prob", "asr_no_speech_prob"), ("seconds", "asr_seconds"),
                             ("n_tokens", "asr_n_tokens")]:
            df.loc[fill, c_to] = b.loc[key[fill], c_from].to_numpy()
        wfill = fill & df["win_ref"].isna() & key.isin(bw.index)
        if wfill.any():
            df.loc[wfill, "win_ref"] = bw.loc[key[wfill]].to_numpy()
        df.loc[fill, "asr_from"] = train_asr_from
    st = [ROOT / "data" / "preds" / f"smartturn_v3__{src}.parquet",
          ROOT / "data" / "fusion" / f"smartturn_v3_train__{src}.parquet"]
    st = pd.concat([pd.read_parquet(p) for p in st if p.exists()]).drop_duplicates("id")
    df = df.merge(st.rename(columns={"p_shift": "st_p"}), on="id", how="left")
    df["st_logit"] = FU.logit(df["st_p"].fillna(0.5))
    df.loc[df["st_p"].isna(), "st_logit"] = np.nan
    if ft_model:
        ft = pd.read_parquet(ROOT / "data" / "preds" / f"{ft_model}__{src}.parquet")[["id", "p_shift"]]
        df = df.merge(ft.rename(columns={"p_shift": "ft_p"}), on="id", how="left")
    return df


SCORERS: dict = {}  # fitted text scorer per view (not in df.attrs: pandas writes attrs into parquet metadata)


def add_text_views(df: pd.DataFrame, tr_idx, va_idx, log: dict) -> list[str]:
    """Lexical features <view>_<feat> and <view>_score for every view with text; returns the views."""
    views = []
    tr, va = df.loc[tr_idx], df.loc[va_idx]
    for v, (col, punct) in VIEWS.items():
        if df[col].isna().all():
            continue
        lex = FU.text_frame(df[col], punct).add_prefix(f"{v}_")
        for c in lex.columns:
            df[c] = lex[c]
        auc, C, scorer = FU.fit_text_scorer(tr[col], tr["label"], va[col], va["label"], punct)
        df[f"{v}_score"] = scorer.predict(df[col])  # val/test: fitted on all train rows
        df.loc[tr_idx, f"{v}_score"] = FU.oof_scores(tr[col], tr["label"], group_column(tr), punct, C)
        log[f"text_scorer_{v}"] = {"C": C, "val_auc": auc}
        SCORERS[v] = scorer
        views.append(v)
        print(f"  text scorer {v}: C={C}, val AUC {auc:.4f}", flush=True)
    return views


def write_preds(name: str, src: str, ids, p) -> None:
    out = ROOT / "data" / "preds" / f"fu_{name}__{src}.parquet"
    pd.DataFrame({"id": np.asarray(ids), "p_shift": np.asarray(p, dtype=float)}).to_parquet(out, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", required=True)
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--ft-model", help="fine-tuned Smart Turn preds name (data/preds/<name>__<source>.parquet)")
    ap.add_argument("--models", default="lr,lgbm")
    ap.add_argument("--lgbm-sets", default="audio,audio_st,audio_asr,audio_asrp,audio_asrp_st,audio_manual,"
                    "audio_mfull", help="feature sets that also get a LightGBM (all get LR)")
    ap.add_argument("--train-asr-from", help="borrow this source's train ASR for train rows without one")
    args = ap.parse_args()

    for src in args.source:
        print(f"== {src}", flush=True)
        df = load_source(src, args.workers, args.ft_model, args.train_asr_from).reset_index(drop=True)
        fit = drop_leak(df)
        has_asr = df["asr_text"].notna()
        # every model trains on the same rows: train rows with an ASR transcript (all of them unless
        # the ASR ran on a train subset), without the next-speaker leak
        tr_idx = fit.index[(fit["split"] == "train") & has_asr.loc[fit.index]]
        va_idx = fit.index[(fit["split"] == "val") & has_asr.loc[fit.index]]
        out_idx = df.index[df["split"].isin(["val", "test"]) & has_asr]
        trall_idx = fit.index[fit["split"] == "train"]
        log = {"n_train": len(tr_idx), "n_train_all": len(trall_idx), "n_val": len(va_idx),
               "n_test": int((df.loc[out_idx, "split"] == "test").sum()),
               "train_asr_from": df.loc[tr_idx, "asr_from"].value_counts().to_dict(),
               "asr_coverage": {k: float(has_asr[df["split"] == k].mean()) for k in ("train", "val", "test")}}
        print(f"  {log}", flush=True)
        (ROOT / "data" / "fusion").mkdir(parents=True, exist_ok=True)
        man_cols = [c for c in df.columns if c in set(load_manifest(ROOT / "data" / "manifests" / f"{src}.parquet").columns)]
        df.loc[out_idx, man_cols].to_parquet(ROOT / "data" / "fusion" / f"manifest_{src}.parquet", index=False)
        views = add_text_views(df, tr_idx, va_idx, log)

        # Manual text model trained on every train row (`mfull`): OOF on train, full fit for val/test.
        if df["text"].notna().any():
            trall = df.loc[trall_idx]
            auc, C, sc_full = FU.fit_text_scorer(trall["text"], trall["label"], df.loc[va_idx, "text"],
                                                 df.loc[va_idx, "label"], punct=False)
            df["mfull_score"] = sc_full.predict(df["text"])
            df.loc[trall_idx, "mfull_score"] = FU.oof_scores(trall["text"], trall["label"], group_column(trall),
                                                             False, C)
            for c in FU.LEX_FEATURES:
                df[f"mfull_{c}"] = df[f"manual_{c}"]
            log["text_scorer_mfull"] = {"C": C, "val_auc": auc}
            print(f"  text scorer mfull (all {len(trall_idx)} train rows): C={C}, val AUC {auc:.4f}", flush=True)

        A = F.MODEL_AUDIO_FEATURES
        lex = {v: [f"{v}_{c}" for c in FU.LEX_FEATURES] + ([f"{v}_{c}" for c in FU.PUNCT_FEATURES]
                                                         if VIEWS[v][1] else []) for v in views}
        txt = {v: lex[v] + [f"{v}_score"] for v in views}
        sets = {"audio": A, "audio_st": A + ["st_logit"]}
        for v in views:
            sets[f"{v}_text"] = txt[v]
            sets[f"audio_{v}"] = A + txt[v]
        has_mfull = "mfull_score" in df.columns
        if has_mfull:
            txt["mfull"] = [f"mfull_{c}" for c in FU.LEX_FEATURES] + ["mfull_score"]
            sets["mfull_text"], sets["audio_mfull"] = txt["mfull"], A + txt["mfull"]
        for v in ("asr", "asrp"):
            if v in views:
                sets[f"audio_{v}_st"] = A + txt[v] + ["st_logit"]
        if "asrp" in views:
            sets["audio_asrp_st_meta"] = A + txt["asrp"] + ["st_logit"] + FU.ASR_META
            sets["asrp_text_meta"] = txt["asrp"] + FU.ASR_META

        run_dir = ROOT / "runs" / "fusion" / src
        run_dir.mkdir(parents=True, exist_ok=True)
        ytr, yva = df.loc[tr_idx, "label"], df.loc[va_idx, "label"]
        models = {}
        lgbm_sets = set(args.lgbm_sets.split(","))
        for sname, cols in sets.items():
            rows = trall_idx if sname.startswith(("mfull", "audio_mfull")) else tr_idx
            for kind in args.models.split(","):
                if kind == "lgbm" and sname not in lgbm_sets:
                    continue
                grid = FU.lr_grid() if kind == "lr" else FU.lgbm_grid(args.workers)
                auc, params, model = FU.fit_best(grid, df.loc[rows, cols], df.loc[rows, "label"],
                                                 df.loc[va_idx, cols], yva)
                name = f"{sname}_{kind}"
                models[name] = (model, cols)
                write_preds(name, src, df.loc[out_idx, "id"], model.predict_proba(df.loc[out_idx, cols])[:, 1])
                log[name] = {"val_auc": auc, "params": params, "features": cols}
                print(f"  {name}: val AUC {auc:.4f} {params}", flush=True)

        # Manual text at training time, Bob's ASR text at test time (the mismatch).
        if {"manual", "asr"} <= set(views):
            swapped = df.loc[out_idx].copy()
            for v, sc in (("manual", SCORERS["manual"]), ("mfull", sc_full if has_mfull else None)):
                if sc is None:
                    continue
                for c in FU.LEX_FEATURES:
                    swapped[f"{v}_{c}"] = swapped[f"asr_{c}"]
                swapped[f"{v}_score"] = sc.predict(swapped["asr_text"])
            for name in [n for n in models if n.startswith(("manual_text", "audio_manual", "mfull_text", "audio_mfull"))]:
                model, cols = models[name]
                p = model.predict_proba(swapped[cols])[:, 1]
                write_preds(f"{name}-asrtest", src, swapped["id"], p)
                m = swapped.index.isin(va_idx)
                log[f"{name}-asrtest"] = {"val_auc": roc_auc_score(swapped.loc[m, "label"], p[m])}

        # Late fusion: logistic stacking on val (grouped CV on val for the val scores).
        score_cols = {"audio": "p_audio", "asr": "asr_score", "asrp": "asrp_score", "st": "st_p"}
        df["p_audio"] = np.nan
        audio_name = "audio_lgbm" if "audio_lgbm" in models else "audio_lr"
        log["late_audio_model"] = audio_name
        df.loc[out_idx, "p_audio"] = models[audio_name][0].predict_proba(df.loc[out_idx, A])[:, 1]
        te_idx = out_idx[df.loc[out_idx, "split"] == "test"]
        va_out, te_out = df.loc[va_idx], df.loc[te_idx]
        combos = {"late_audio_st": ["audio", "st"], "late_audio_asr": ["audio", "asr"], "late_audio_asrp": ["audio", "asrp"],
                  "late_audio_asrp_st": ["audio", "asrp", "st"]}
        if "ft_p" in df.columns:
            score_cols["ft"] = "ft_p"
            combos |= {"late_audio_ft": ["audio", "ft"], "late_audio_asrp_ft": ["audio", "asrp", "ft"],
                       "late_audio_asrp_st_ft": ["audio", "asrp", "st", "ft"], "late_asrp_ft": ["asrp", "ft"]}
        for name, parts in combos.items():
            cols = [score_cols[p] for p in parts]
            oof, p_te, m = FU.late_fusion(va_out[cols], va_out["label"], group_column(va_out), te_out[cols])
            # val rows of the eval include the leak rows: score them with the full model (θ picking uses
            # the OOF scores of the non-leak val rows, the leak rows are dropped by --drop-leak anyway)
            write_preds(name, src, np.r_[va_out["id"], te_out["id"]], np.r_[oof, p_te])
            log[name] = {"inputs": cols, "coef": m.coef_.ravel().round(3).tolist(),
                         "oof_val_auc": roc_auc_score(va_out["label"], oof)}
            print(f"  {name}: OOF val AUC {log[name]['oof_val_auc']:.4f}, coef {log[name]['coef']}", flush=True)

        # Importance of the main fused models
        for name in ("audio_asrp_st_lgbm", "audio_asrp_st_lr", "audio_asrp_lgbm"):
            if name in models:
                model, cols = models[name]
                Xva = df.loc[va_idx, cols]
                perm = permutation_importance(model, Xva, yva, scoring="roc_auc", n_repeats=5, random_state=0)
                imp = pd.DataFrame({"feature": cols, "perm_auc_drop": perm.importances_mean,
                                    "perm_std": perm.importances_std})
                if hasattr(model, "booster_"):
                    g = model.booster_.feature_importance(importance_type="gain")
                    imp["lgbm_gain_share"] = g / g.sum()
                imp.sort_values("perm_auc_drop", ascending=False).to_csv(run_dir / f"importance_{name}.csv", index=False)
        (run_dir / "summary.json").write_text(json.dumps(log, indent=2, default=str))
        keep = ["id", "split", "label", "asr_text", "win_ref", "asr_seconds", "asr_n_tokens"] + \
               [c for c in df.columns if c.endswith("_score")] + ["p_audio", "st_p"] + \
               (["ft_p"] if "ft_p" in df.columns else [])
        df[keep].to_parquet(run_dir / "scores.parquet", index=False)


if __name__ == "__main__":
    main()
