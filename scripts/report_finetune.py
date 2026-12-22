"""Tables and plots for reports/finetune.md from data/preds/smartturn_ft_*.

    uv run python scripts/report_finetune.py            # -> runs/smartturn_ft/summary_*.csv, reports/finetune_curve.png
    uv run python scripts/report_finetune.py --harness  # also reports/eval_ft_<source>.md via turntaking.eval

AMI numbers: test split, next-speaker leak dropped, θ picked on AMI val (the harness's two operating points,
fallback 1500 ms), 95% CIs from 1000 speaker resamples. Smart Turn numbers: the fixed 8000-clip test subset
that every run scores (zero-shot restricted to the same ids), threshold-free AUC, CIs over examples.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from turntaking.eval import metrics as M  # noqa: E402
from turntaking.eval.__main__ import evaluate  # noqa: E402
from turntaking.manifest import ROOT, drop_leak, group_column, load_manifest  # noqa: E402

PREDS = ROOT / "data/preds"
RUNS = ROOT / "runs/smartturn_ft"
AMI = ("ami_array", "ami_headset", "ami_headset_bobsim")
ST = ("smartturn", "smartturn_bobsim")
SIZES = {"n500": 500, "n1000": 1000, "n2000": 2000, "main": None}


def ft_models() -> list[str]:
    names = {p.stem.split("__")[0] for p in PREDS.glob("smartturn_ft_*__ami_array.parquet")}
    return sorted(names)


def classical(src: str) -> list[str]:
    if src == "ami_headset_bobsim":  # trained on clean headset audio, applied to Bob-sim (phase 1)
        return ["lr-ami_headset", "rf-ami_headset", "lgbm-ami_headset", "lr_text-ami_headset"]
    return ["lr", "rf", "lgbm", "lr_text"]


def pred(model: str, src: str) -> pd.DataFrame | None:
    p = PREDS / f"{model}__{src}.parquet"
    return pd.read_parquet(p)[["id", "p_shift"]] if p.exists() else None


def ami_rows(models: list[str], n_boot: int) -> pd.DataFrame:
    rows = []
    for src in AMI:
        man = drop_leak(load_manifest(ROOT / f"data/manifests/{src}.parquet"))
        preds = {m: p for m in models if (p := pred(m, src)) is not None}
        res = evaluate(man, preds, "test", fallbacks=(1500,), n_boot=n_boot)
        cls = res["classification"].set_index("model")
        op = res["operational"]
        for m in preds:
            r = {"source": src, "model": m, **{k: cls.loc[m, k] for k in ("auc", "auc_lo", "auc_hi", "bal_acc")
                                                 if k in cls.columns}}
            for how, tag in (("same interruptions as 700 ms", "si"), ("same latency as 700 ms", "sl")):
                o = op[(op["model"] == m) & (op["theta_from"] == how)]
                if len(o):
                    o = o.iloc[0]
                    for k in ("latency_mean", "interruption_rate", "timer_same_int", "latency_mean_lo",
                              "latency_mean_hi", "interruption_rate_lo", "interruption_rate_hi"):
                        r[f"{tag}_{k}"] = o.get(k, np.nan)
            rows.append(r)
        tm = res["timers"]
        t700 = tm[tm["latency_mean"] == 700].iloc[0]
        rows.append({"source": src, "model": "timer 700 ms", "si_latency_mean": 700.0,
                     "si_interruption_rate": t700["interruption_rate"], "si_timer_same_int": 700.0})
    df = pd.DataFrame(rows)
    # ms saved per shift vs the timer that interrupts as often as the model did on test (positive = faster)
    df["si_saving_ms"] = df["si_timer_same_int"] - df["si_latency_mean"]
    return df


def st_rows(models: list[str], n_boot: int) -> pd.DataFrame:
    """AUC on the shared Smart Turn test subset (ids every fine-tuned run scored)."""
    rows = []
    rng = np.random.default_rng(0)
    for src in ST:
        man = load_manifest(ROOT / f"data/manifests/{src}.parquet")
        man = man[man["split"] == "test"]
        ref = pred(next(m for m in models if m.startswith("smartturn_ft_")), src)
        if ref is None:
            continue
        sub = man[man["id"].isin(set(ref["id"]))]
        boots = [rng.integers(0, len(sub), len(sub)) for _ in range(n_boot)]
        for m in models:
            p = pred(m, src)
            if p is None:
                continue
            t = sub.merge(p, on="id", how="inner")
            if len(t) < len(sub):
                continue
            y, s = t["label"].to_numpy(), t["p_shift"].to_numpy()
            a = M.safe_auc(t)
            bs = [M.safe_auc(pd.DataFrame({"label": y[b], "p_shift": s[b]})) for b in boots]
            acc = ((s >= 0.5) == y).mean()
            en = t["language"].isin(["en", "es"]).to_numpy()
            rows.append({"source": src, "model": m, "n": len(t), "auc": a, "auc_lo": np.percentile(bs, 2.5),
                         "auc_hi": np.percentile(bs, 97.5), "acc@0.5": acc,
                         "auc_en_es": M.safe_auc(t[en])})
    return pd.DataFrame(rows)


def curve(ami: pd.DataFrame, st: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in ami["model"].unique():
        mm = re.match(r"smartturn_ft_(n\d+|main)_s(\d+)$", m)
        if not mm:
            continue
        size = SIZES[mm.group(1)]
        cfg = json.loads((RUNS / m.removeprefix("smartturn_ft_") / "config.json").read_text())
        r = {"model": m, "seed": int(mm.group(2)), "n_ami_pauses": cfg["n_ami_pauses"],
             "n_ami_clips": cfg["n_ami_clips"], "n_st_clips": cfg["n_st_clips"], "size": size}
        for src in AMI:
            x = ami[(ami["model"] == m) & (ami["source"] == src)].iloc[0]
            r[f"auc_{src}"] = x["auc"]
            r[f"lat_{src}"] = x.get("si_latency_mean", np.nan)
            r[f"timer_{src}"] = x.get("si_timer_same_int", np.nan)
        for src in ST:
            x = st[(st["model"] == m) & (st["source"] == src)]
            r[f"auc_{src}"] = x["auc"].iloc[0] if len(x) else np.nan
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["n_ami_pauses", "seed"])


def plot_curve(cv: pd.DataFrame, ami: pd.DataFrame, st: pd.DataFrame, out: Path) -> None:
    colors = {"ami_array": "#257de0", "ami_headset": "#f47230", "ami_headset_bobsim": "#00b894",
              "smartturn": "#6a4ce2", "smartturn_bobsim": "#ee7fac"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=130)
    for ax, srcs, title in ((axes[0], AMI, "AMI test (leak dropped)"),
                            (axes[1], ST, "Smart Turn test subset (forgetting)")):
        for src in srcs:
            g = cv.groupby("n_ami_pauses")[f"auc_{src}"]
            x = np.array(sorted(cv["n_ami_pauses"].unique()))
            ax.plot(x, g.mean().reindex(x), "o-", color=colors[src], label=src, lw=1.6)
            ax.scatter(cv["n_ami_pauses"], cv[f"auc_{src}"], s=10, color=colors[src], alpha=0.5)
            tab = ami if src in AMI else st
            z = tab[(tab["model"] == "smartturn_v3_fp32" if src in AMI else tab["model"] == "smartturn_v3")
                    & (tab["source"] == src)]
            if len(z):
                ax.axhline(z["auc"].iloc[0], color=colors[src], ls=":", lw=1)
        if srcs == AMI:
            for src in AMI:
                c = ami[(ami["source"] == src) & ami["model"].str.startswith("lr_text")]
                if len(c):
                    ax.axhline(c["auc"].iloc[0], color=colors[src], ls="--", lw=0.8, alpha=0.6)
        ax.set_xscale("log")
        ax.set_xticks([500, 1000, 2000, 3800])
        ax.set_xticklabels(["500", "1000", "2000", "all (~3.8k)"])
        ax.set_xlabel("AMI train pauses used (each as array + headset + Bob-sim clip)")
        ax.set_ylabel("AUC")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("Fine-tuned Smart Turn vs AMI training size — dotted: zero-shot; dashed: lr_text (transcript)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def harness(ft: list[str]) -> None:
    """The standard eval reports (reports/eval_ft_<source>.md + .png) for the main comparison."""
    main_ft = [m for m in ft if re.search(r"_(main_s\d|frozen_s0|amionly_s0)$", m)]
    for src in AMI:
        preds = ["smartturn_v3", "smartturn_v3_fp32", *classical(src), *main_ft]
        args = [a for m in preds if (PREDS / f"{m}__{src}.parquet").exists()
                for a in ("--preds", str(PREDS / f"{m}__{src}.parquet"))]
        for query, suffix in ((None, ""), ("reason != 'floor_taken'", "_no_floor_taken")):
            cmd = [sys.executable, "-m", "turntaking.eval", "--manifest", f"data/manifests/{src}.parquet", *args,
                   "--split", "test", "--drop-leak", "--bootstrap", "1000", "--bootstrap-by", "speaker",
                   "--out", f"reports/eval_ft_{src}{suffix}.md"]
            if query:
                cmd += ["--query", query]
            subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
            print(f"reports/eval_ft_{src}{suffix}.md")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--harness", action="store_true")
    args = ap.parse_args()
    ft = ft_models()
    models = ["smartturn_v3", "smartturn_v3_fp32", *ft]
    ami = ami_rows(models + sorted({c for s in AMI for c in classical(s)}), args.boot)
    ami.to_csv(RUNS / "summary_ami.csv", index=False)
    trim = sorted({p.stem.split("__")[0] for p in PREDS.glob("smartturn_*_trim200__smartturn.parquet")})
    st = st_rows(["smartturn_v3", "smartturn_v3_fp32", *ft, *trim], args.boot)
    st.to_csv(RUNS / "summary_smartturn.csv", index=False)
    cv = curve(ami, st)
    cv.to_csv(RUNS / "summary_curve.csv", index=False)
    plot_curve(cv, ami, st, ROOT / "reports/finetune_curve.png")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(ami.round(3).to_string(index=False))
    print(st.round(4).to_string(index=False))
    print(cv.round(3).to_string(index=False))
    if args.harness:
        harness(ft)


if __name__ == "__main__":
    main()
