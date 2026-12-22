"""Evaluate prediction files against a manifest; write a markdown report and a latency-vs-interruptions plot.

    uv run python -m turntaking.eval --manifest data/manifests/ami_array.parquet \
        --preds data/preds/lgbm__ami_array.parquet --preds data/preds/smartturn_v3__ami_array.parquet \
        --split test --out reports/eval_ami_array.md

Thresholds are chosen on the val split when the prediction file has val rows (otherwise 0.5 / reported):
- the classification threshold maximises balanced accuracy on val;
- two operational points per fallback, compared with the `--budget-timer` (Bob's current 700 ms timer):
  the lowest-latency θ whose val interruption rate is no worse than the timer's, and the
  fewest-interruptions θ whose val mean latency is no worse than the timer's.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from turntaking.eval import metrics as M  # noqa: E402
from turntaking.manifest import drop_leak, group_column, load_manifest  # noqa: E402

# Categorical palette (fixed order, colour follows the model).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def model_name(path: Path) -> str:
    """data/preds/<model>__<source>.parquet -> <model>"""
    return Path(path).stem.split("__")[0]


def load_preds(path: Path) -> pd.DataFrame:
    p = pd.read_parquet(path)
    missing = {"id", "p_shift"} - set(p.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if p["id"].duplicated().any():
        raise ValueError(f"{path}: duplicate ids")
    return p[["id", "p_shift"]]


def evaluate(man: pd.DataFrame, preds: dict[str, pd.DataFrame], split: str = "test",
             fallbacks=M.FALLBACKS_MS, timers_ms=M.TIMERS_MS, budget_timer: float = 700,
             n_boot: int = 0, boot_by: str = "speaker") -> dict:
    """All the numbers of the report, as DataFrames. n_boot > 0 adds 95% CIs (resampling speakers/meetings)."""
    test = man[man["split"] == split]
    if n_boot:
        key = test["session"] if boot_by == "session" else group_column(test)
    val = man[man["split"] == "val"]
    has_pause = (test["label"].eq(0) & test["pause_ms"].notna()).any()
    cls_rows, op_rows, curves = [], [], []
    for name, p in preds.items():
        t = test.merge(p, on="id", how="inner")
        v = val.merge(p, on="id", how="inner")
        if t.empty:
            print(f"warning: {name} has no predictions for split {split!r}, skipped")
            continue
        val_ok = len(v) > 0 and v["label"].nunique() == 2
        thr = M.best_threshold(v["label"].to_numpy(), v["p_shift"].to_numpy()) if val_ok else 0.5
        c = M.classification(t["label"], t["p_shift"], thr)
        c.update(model=name, coverage=len(t) / len(test), threshold_from="val" if val_ok else "default")
        if n_boot:
            g = t["id"].map(dict(zip(test["id"], key)))
            c["auc_lo"], c["auc_hi"] = M.bootstrap(t, M.safe_auc, g, n_boot)[:, 0]
        cls_rows.append(c)
        for fb in fallbacks:
            cv = M.curve(t, fb).assign(model=name)
            curves.append(cv)
            v_scored = (v["label"].eq(0) & v["pause_ms"].notna()).any()
            if has_pause and v_scored:  # two ways to compare with Bob's timer, θ picked on val
                bt = M.timer(v, budget_timer)
                points = [(M.theta_for_budget(v, fb, bt["interruption_rate"]), f"same interruptions as {int(budget_timer)} ms")]
                if fb > budget_timer:  # with fallback <= timer, "same latency" is the timer itself
                    points.append((M.theta_for_latency(v, fb, bt["latency_mean"]), f"same latency as {int(budget_timer)} ms"))
            else:
                points = [(thr, "classification threshold")]
            for theta, how in points:
                r = M.policy(t, theta, fb)
                r.update(model=name, theta_from=how)
                if has_pause:
                    r["timer_same_int"] = M.timer_latency_at(test, r["interruption_rate"])
                if n_boot:
                    ci = M.bootstrap(t, lambda d: [M.policy(d, theta, fb)[k] for k in ("latency_mean", "interruption_rate")],
                                     g, n_boot)
                    r["latency_mean_lo"], r["interruption_rate_lo"] = ci[0]
                    r["latency_mean_hi"], r["interruption_rate_hi"] = ci[1]
                op_rows.append(r)
    return {
        "test": test,
        "has_pause": has_pause,
        "classification": pd.DataFrame(cls_rows),
        "operational": pd.DataFrame(op_rows).sort_values(["theta_from", "fallback_ms", "model"], kind="stable")
        if op_rows else pd.DataFrame(),
        "timers": timers_table(test, timers_ms, key if n_boot else None, n_boot),
        "curves": pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(),
    }


def timers_table(test, timers_ms, key, n_boot) -> pd.DataFrame:
    tm = M.timers(test, timers_ms)
    if n_boot:
        cis = [M.bootstrap(test, lambda d, x=x: M.timer(d, x)["interruption_rate"], key, n_boot)[:, 0]
               for x in timers_ms]
        tm["interruption_rate_lo"], tm["interruption_rate_hi"] = np.array(cis).T
    return tm


def plot(res: dict, out_png: Path, title: str) -> None:
    """One panel per fallback. Colour = model family; dashed = trained on another source."""
    xcol = "interruption_rate" if res["has_pause"] else "early_answer_holds"
    curves = res["curves"]
    fallbacks = sorted(curves["fallback_ms"].unique()) if len(curves) else [None]
    fig, axes = plt.subplots(1, len(fallbacks), figsize=(5.2 * len(fallbacks), 4.8), dpi=130, sharey=True,
                             squeeze=False)
    names = list(dict.fromkeys(curves["model"])) if len(curves) else []
    bases = list(dict.fromkeys(n.split("-")[0] for n in names))
    dense = M.timers(res["test"], np.arange(200, 2001, 50)) if res["has_pause"] else None
    for ax, fb in zip(axes[0], fallbacks):
        for name in names:
            i = bases.index(name.split("-")[0])
            cv = curves[(curves["model"] == name) & (curves["fallback_ms"] == fb)].sort_values("theta")
            ax.plot(100 * cv[xcol], cv["latency_mean"], "-" if "-" not in name else "--",
                    color=COLORS[i] if i < len(COLORS) else plt.cm.tab20(i % 20), lw=1.6, label=name)
        if res["has_pause"]:
            tm = res["timers"]
            ax.plot(100 * dense["interruption_rate"], dense["latency_mean"], ":", color="#191919", lw=1,
                    label="fixed timer")
            ax.scatter(100 * tm["interruption_rate"], tm["latency_mean"], s=30, color="#191919", zorder=5)
            for _, r in tm.iterrows():
                ax.annotate(f"{int(r['fallback_ms'])}", (100 * r["interruption_rate"], r["latency_mean"]),
                            textcoords="offset points", xytext=(5, 4), fontsize=7, color="#666666")
            ax.set_xlabel("interruptions: holds answered before the speaker resumes (%)", fontsize=9)
        else:
            ax.set_xlabel("holds answered at the decision point (%)\n"
                          "(lower bound on interruptions; pause_ms unknown, timers can't be placed)", fontsize=9)
        ax.set_title(f"fallback {int(fb)} ms" if fb else "", fontsize=10)
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel("mean latency on shifts (ms after pause onset)", fontsize=9)
    axes[0][-1].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle(title + " — timer points labelled in ms; dashed = model trained on another source", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def fmt(df: pd.DataFrame, cols: dict[str, str]) -> str:
    """DataFrame -> markdown table with the given {column: header} and sensible number formats."""
    def cell(v, c):
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return "–"
            if c.startswith(("interruption_rate", "early_answer_holds", "coverage")):
                return f"{100 * v:.1f}%"
            if c.startswith(("latency", "timer_same")) or c in ("fallback_ms",):
                return f"{v:.0f}"
            return f"{v:.3f}"
        return str(v)
    def cell_ci(r, c):
        s = cell(r[c], c)
        if f"{c}_lo" in r and not pd.isna(r[f"{c}_lo"]):
            s += f" ({cell(r[f'{c}_lo'], c)}–{cell(r[f'{c}_hi'], c)})"
        return s
    lines = ["| " + " | ".join(cols.values()) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(cell_ci(r, c) for c in cols) + " |")
    return "\n".join(lines)


def report(res: dict, manifest: str, split: str, png_name: str, notes: str = "") -> str:
    t = res["test"]
    holds = t[t["label"] == 0]
    n_unknown = int(holds["pause_ms"].isna().sum())
    out = [
        f"# Evaluation: `{manifest}`, split `{split}`",
        "",
        f"{len(t)} examples, {t['label'].mean():.1%} shifts. Holds with known pause_ms: "
        f"{len(holds) - n_unknown}/{len(holds)} ({n_unknown} excluded from interruption rates).",
        "",
        notes,
        "",
        "## Classification",
        "",
        fmt(res["classification"], {"model": "model", "coverage": "coverage", "auc": "AUC",
                                    "bal_acc": "bal. acc", "f1_shift": "F1 shift", "brier": "Brier",
                                    "threshold": "threshold", "threshold_from": "threshold from"}),
        "",
    ]
    if res["has_pause"]:
        out += ["## Fixed timers", "",
                fmt(res["timers"], {"model": "timer", "latency_mean": "latency (ms)",
                                    "interruption_rate": "interruptions"}), ""]
    out += ["## Operational policy (answer at decision point if p ≥ θ, else wait for the fallback)", "",
            fmt(res["operational"], {"model": "model", "fallback_ms": "fallback ms", "theta": "θ",
                                     "theta_from": "θ chosen on val for", "latency_mean": "mean latency",
                                     "latency_median": "median latency", "interruption_rate": "interruptions",
                                     "early_answer_holds": "holds answered early",
                                     **({"timer_same_int": "timer with same interruptions (ms)"}
                                        if res["has_pause"] else {})}),
            "", f"![latency vs interruptions]({png_name})", ""]
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--preds", action="append", default=[], help="prediction parquet (repeatable)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True, help="markdown report path; the PNG goes next to it")
    ap.add_argument("--budget-timer", type=float, default=700)
    ap.add_argument("--drop-leak", action="store_true",
                    help="drop examples whose clip contains the next speaker (next_other_ms < decision_ms)")
    ap.add_argument("--query", help="pandas query to evaluate a subset, e.g. \"reason != 'floor_taken'\"")
    ap.add_argument("--ignore-val", action="append", default=[], metavar="MODEL",
                    help="don't pick this model's thresholds on val (val is in its training data); 0.5 instead")
    ap.add_argument("--bootstrap", type=int, default=0, help="resamples for 95%% CIs (0 = none)")
    ap.add_argument("--bootstrap-by", choices=["speaker", "session"], default="speaker")
    args = ap.parse_args(argv)

    man = load_manifest(args.manifest)
    notes = []
    if args.drop_leak:
        n = len(man)
        man = drop_leak(man)
        notes.append(f"Dropped {n - len(man)} examples whose clip contains the next speaker (`--drop-leak`).")
    if args.query:
        n = len(man)
        man = man.query(args.query)
        notes.append(f"Subset `{args.query}`: kept {len(man)}/{n} examples (val and test).")
    if args.bootstrap:
        t = man[man["split"] == args.split]
        groups = t["session"] if args.bootstrap_by == "session" else group_column(t)
        what = args.bootstrap_by + "s" if (t[args.bootstrap_by] != "").all() else f"{args.bootstrap_by}s (examples where unknown)"
        notes.append(f"Brackets: 95% bootstrap interval, {args.bootstrap} resamples of whole {what}; "
                     f"test has {groups.nunique()} groups.")
    preds = {model_name(Path(p)): load_preds(Path(p)) for p in args.preds}
    val_ids = set(man.loc[man["split"] == "val", "id"])
    for name in args.ignore_val:
        if name in preds:
            preds[name] = preds[name][~preds[name]["id"].isin(val_ids)]
            notes.append(f"`{name}`: val not used (in its training data), threshold 0.5.")
    res = evaluate(man, preds, args.split, budget_timer=args.budget_timer, n_boot=args.bootstrap,
                   boot_by=args.bootstrap_by)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    png = out.with_suffix(".png")
    plot(res, png, f"Latency vs interruptions — {Path(args.manifest).stem} ({args.split})")
    out.write_text(report(res, args.manifest, args.split, png.name, " ".join(notes)))
    print(out.read_text())


if __name__ == "__main__":
    main()
