"""Classical baselines on the interpretable features: logistic regression, Random Forest, LightGBM.

    uv run python scripts/train_classical.py --train smartturn
    uv run python scripts/train_classical.py --train ami_headset --also-test ami_array --drop-leak
    uv run python scripts/train_classical.py --train ami_headset --also-test ami_headset_bobsim --predict-only

For each model: hyperparameters by a small grid on the val split (AUC), refit is not needed (val is only for
selection). Splits come from the manifest, which groups them by speaker/session. Writes
  data/preds/<model>__<train>.parquet            val + test rows of the training source
  data/preds/<model>-<train>__<other>.parquet    val + test rows of each --also-test source (no retraining)
  runs/classical/<train>/<model>.joblib, summary.json, importance_<model>.csv
Models: lr, rf, lgbm on audio features; lr_text, lgbm_text add text features when the source has text.
--drop-leak leaves out of train/val the clips that contain the next speaker (see manifest.drop_leak);
predictions are still written for every val/test row, so the evaluation can filter or not.
--predict-only reuses the saved models of --train (runs/classical/<train>/) on the --also-test sources.
--trim-silence-ms 200 cuts each clip's trailing silence to 200 ms first (Smart Turn: the amount of silence
differs by class there, a shortcut Bob doesn't have).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from turntaking import features as F
from turntaking.manifest import ROOT, drop_leak, load_manifest


def lr_grid():
    for alpha in (1000.0, 100.0, 10.0, 1.0, 0.1):  # L2 strength (alpha = 1/C)
        yield {"alpha": alpha}, make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                              StandardScaler(), LogisticRegression(alpha=alpha, max_iter=2000))


def rf_grid(jobs):
    for leaf, feats in itertools.product((1, 5, 20), ("sqrt", 0.5)):
        yield ({"min_samples_leaf": leaf, "max_features": feats},
               make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, max_features=feats,
                                                    n_jobs=jobs, random_state=0)))


def lgbm_grid(jobs):
    for leaves, min_child in itertools.product((15, 63), (20, 100)):
        yield ({"num_leaves": leaves, "min_child_samples": min_child},
               lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=leaves,
                                  min_child_samples=min_child, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, n_jobs=jobs, random_state=0, verbose=-1))


def fit_best(name, grid, Xtr, ytr, Xva, yva):
    """Fit every grid point, keep the best val AUC."""
    best = None
    for params, model in grid:
        t = time.time()
        if isinstance(model, lgb.LGBMClassifier):  # early stopping on val picks n_estimators
            model.fit(Xtr, ytr, eval_X=(Xva,), eval_y=(yva,), eval_metric="auc",
                      callbacks=[lgb.early_stopping(100, verbose=False)])
            params = params | {"n_estimators": int(model.best_iteration_ or model.n_estimators)}
        else:
            model.fit(Xtr, ytr)
        auc = roc_auc_score(yva, model.predict_proba(Xva)[:, 1])
        print(f"  {name} {params}: val AUC {auc:.4f} ({time.time() - t:.0f}s)")
        if best is None or auc > best[0]:
            best = (auc, params, model)
    return best


def load(source: str, workers: int, root: Path, trim_ms: float | None = None) -> pd.DataFrame:
    man = load_manifest(root / "data" / "manifests" / f"{source}.parquet")
    feats = F.build(man, F.feature_path(source, root, trim_ms), workers, root, trim_ms=trim_ms)
    return man.merge(feats, on="id")


def write_preds(model, cols, df, path):
    rows = df[df["split"].isin(["val", "test"])]
    out = pd.DataFrame({"id": rows["id"].to_numpy(), "p_shift": model.predict_proba(rows[cols])[:, 1]})
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)


def importance(model, cols, Xva, yva, jobs) -> pd.DataFrame:
    sub = Xva.sample(min(len(Xva), 5000), random_state=0)
    perm = permutation_importance(model, sub, yva.loc[sub.index], scoring="roc_auc", n_repeats=5,
                                  random_state=0, n_jobs=1)
    imp = pd.DataFrame({"feature": cols, "perm_auc_drop": perm.importances_mean, "perm_std": perm.importances_std})
    if isinstance(model, lgb.LGBMClassifier):
        gain = model.booster_.feature_importance(importance_type="gain")
        imp["lgbm_gain_share"] = gain / gain.sum()
    return imp.sort_values("perm_auc_drop", ascending=False)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="source to train on (data/manifests/<source>.parquet)")
    ap.add_argument("--also-test", action="append", default=[], help="other sources to predict on")
    ap.add_argument("--models", default="lr,rf,lgbm")
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--max-train", type=int, default=100_000, help="subsample train rows (speed)")
    ap.add_argument("--drop-leak", action="store_true", help="train/select without next-speaker clips")
    ap.add_argument("--predict-only", action="store_true", help="load saved models, predict --also-test")
    ap.add_argument("--trim-silence-ms", type=float,
                    help="cut every clip's trailing silence to this before features (Smart Turn: 200)")
    ap.add_argument("--root", type=Path, default=ROOT, help="project folder (tests use a temp dir)")
    args = ap.parse_args(argv)
    root = args.root

    run_dir = root / "runs" / "classical" / args.train
    if args.predict_only:
        summary = json.loads((run_dir / "summary.json").read_text())
        for src in args.also_test:
            odf = load(src, args.workers, root, args.trim_silence_ms)
            for name, info in summary.items():
                model = joblib.load(run_dir / f"{name}.joblib")
                write_preds(model, info["features"], odf, root / "data" / "preds" / f"{name}-{args.train}__{src}.parquet")
                print(f"{name}-{args.train}__{src}: {len(odf)} rows")
        return

    df = load(args.train, args.workers, root, args.trim_silence_ms)
    fit_df = drop_leak(df) if args.drop_leak else df
    if args.drop_leak:
        print(f"--drop-leak: {len(df) - len(fit_df)} clips with the next speaker left out of train/val")
    tr, va = fit_df[fit_df["split"] == "train"], fit_df[fit_df["split"] == "val"]
    if len(tr) > args.max_train:
        tr = tr.sample(args.max_train, random_state=0)
    others = {s: load(s, args.workers, root, args.trim_silence_ms) for s in args.also_test}
    has_text = tr["has_text"].mean() > 0.1
    feature_sets = {"": F.MODEL_AUDIO_FEATURES}
    if has_text:
        feature_sets["_text"] = F.MODEL_AUDIO_FEATURES + F.MODEL_TEXT_FEATURES
    print(f"{args.train}: train {len(tr)}, val {len(va)}, shift rate {tr['label'].mean():.2f}, text: {has_text}")

    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    grids = {"lr": lambda: lr_grid(), "rf": lambda: rf_grid(args.workers), "lgbm": lambda: lgbm_grid(args.workers)}
    for suffix, cols in feature_sets.items():
        for kind in args.models.split(","):
            if suffix and kind == "rf":  # keep the text variants to the linear model and boosting
                continue
            name = kind + suffix
            auc, params, model = fit_best(name, grids[kind](), tr[cols], tr["label"], va[cols], va["label"])
            print(f"{name}: best {params}, val AUC {auc:.4f}")
            summary[name] = {"val_auc": auc, "params": params, "features": cols, "n_train": len(tr),
                             "drop_leak": args.drop_leak, "trim_silence_ms": args.trim_silence_ms}
            joblib.dump(model, run_dir / f"{name}.joblib")
            write_preds(model, cols, df, root / "data" / "preds" / f"{name}__{args.train}.parquet")
            for src, odf in others.items():
                write_preds(model, cols, odf, root / "data" / "preds" / f"{name}-{args.train}__{src}.parquet")
            if kind in ("lgbm", "lr"):
                imp = importance(model, cols, va[cols], va["label"], args.workers)
                imp.to_csv(run_dir / f"importance_{name}.csv", index=False)
                print(imp.head(10).round(4).to_string(index=False))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
