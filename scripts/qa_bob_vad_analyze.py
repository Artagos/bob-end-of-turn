"""QA: the headline operating-point analysis, redone on pauses found by Bob's own VAD.

Reads runs/qa/bob_vad/preds_{bobvad,refcut,std_ami_headset_bobsim}.parquet (scripts/qa_bob_vad_score.py)
and writes runs/qa/bob_vad/analysis.md (+ .json). Metrics: turntaking.eval.metrics, same procedure as
scripts/fallback_tuning.py (θ for the 700 ms timer's val interruption rate, F on a 700..1500 grid with the
lowest val latency), 95% CIs from 1000 speaker resamples.

    uv run --no-sync python scripts/qa_bob_vad_analyze.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from turntaking.eval import metrics as M
from turntaking.manifest import ROOT, drop_leak

OUT = ROOT / "runs/qa/bob_vad"
GRID = list(range(700, 1501, 50))
HEADLINE = (0.5254037104659345, 950)
N_BOOT = 1000


def md(df: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "–" if np.isnan(v) else fmt.format(v)
        return str(v)
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def pick(va: pd.DataFrame) -> tuple[float, int, float]:
    budget = M.timer(va, 700)["interruption_rate"]
    best = None
    for f in GRID:
        th = M.theta_for_budget(va, f, budget)
        lat = M.policy(va, th, f)["latency_mean"]
        if best is None or lat < best[0]:
            best = (lat, f, th)
    return best[2], best[1], budget


def op_row(name: str, te: pd.DataFrame, th: float, f: int, how: str) -> dict:
    def stat(d):
        q = M.policy(d, th, f)
        t700 = M.timer(d, 700)["interruption_rate"]
        return [q["latency_mean"], q["interruption_rate"], M.timer_latency_at(d, q["interruption_rate"]) - q["latency_mean"],
                t700, M.safe_auc(d)]
    v = stat(te)
    lo, hi = M.bootstrap(te, stat, te["spk"], n=N_BOOT)
    ci = lambda i, fmt: f"{fmt.format(v[i])} ({fmt.format(lo[i])} to {fmt.format(hi[i])})"  # noqa: E731
    return {"set": name, "θ / F from": how, "θ": round(th, 4), "F ms": f, "pauses": len(te),
            "shift %": f"{100 * te.label.mean():.1f}", "speakers": te.spk.nunique(),
            "AUC": ci(4, "{:.3f}"), "700 ms timer interrupts": ci(3, "{:.1%}"),
            "model mean wait ms": ci(0, "{:.0f}"), "model interrupts": ci(1, "{:.1%}"),
            "saved vs same-interruption timer ms": ci(2, "{:+.0f}"),
            "_saved": v[2], "_saved_lo": lo[2], "_saved_hi": hi[2]}


def paired_auc(a: pd.DataFrame, b: pd.DataFrame, key: str = "key") -> dict:
    """AUC(b) - AUC(a) on the same pauses (joined on key), speaker-resampled CI."""
    j = a[[key, "label", "p_shift", "spk"]].merge(b[[key, "p_shift"]], on=key, suffixes=("_a", "_b"))

    def stat(d):
        return [M.safe_auc(d.assign(p_shift=d.p_shift_a)), M.safe_auc(d.assign(p_shift=d.p_shift_b))]
    v = stat(j)
    vals = []
    g = j["spk"].to_numpy()
    rows_of = [np.flatnonzero(g == u) for u in pd.unique(g)]
    rng = np.random.default_rng(0)
    for _ in range(N_BOOT):
        d = j.iloc[np.concatenate([rows_of[i] for i in rng.integers(0, len(rows_of), len(rows_of))])]
        s = stat(d)
        vals.append(s[1] - s[0])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return {"pauses": len(j), "AUC a": v[0], "AUC b": v[1], "b - a": v[1] - v[0], "lo": lo, "hi": hi,
            "spearman(p_a, p_b)": j[["p_shift_a", "p_shift_b"]].corr("spearman").iloc[0, 1]}


def main() -> None:
    bob = pd.read_parquet(OUT / "preds_bobvad.parquet")
    bob["decision_ms"] = 200.0
    for c in ("gt_eligible", "gt_detectable"):
        bob[c] = bob[c].astype(str) == "True"
    std = pd.read_parquet(ROOT / "data/fusion/manifest_ami_headset_bobsim.parquet").merge(
        pd.read_parquet(OUT / "preds_std_ami_headset_bobsim.parquet"), on="id")
    std = drop_leak(std).rename(columns={"speaker": "spk"})
    std["key"] = std["session"] + ":" + std["speaker_letter"] + ":" + std["onset_s"].round(4).astype(str)
    orig = pd.read_parquet(ROOT / "data/preds/smartturn_ft_main_s0__ami_headset_bobsim.parquet")
    chk = std[["id", "p_shift"]].merge(orig, on="id", suffixes=("", "_report"))
    agree = {"clips": len(chk), "max |Δp|": float((chk.p_shift - chk.p_shift_report).abs().max()),
             "pearson": float(chk[["p_shift", "p_shift_report"]].corr().iloc[0, 1])}
    out, res = ["# QA: fine-tuned Smart Turn on pauses found by Bob's own VAD (analysis tables)", ""], {}
    out += [f"fp32 ONNX vs the report's torch/bf16 predictions on the standard Bob-sim clips: {agree}", ""]

    # ------------------------------------------------------------- detection
    det = []
    for split in ("val", "test"):
        b = bob[bob.split == split]
        det.append({"split": split, "meetings": b.meeting.nunique(), "speakers": b.spk.nunique(),
                    "Bob-VAD pauses": len(b), "recorder shift %": 100 * b.label.mean(),
                    "matched to an AMI pause ±100 ms %": 100 * b.matched.mean(),
                    "matched + AMI-eligible": int((b.matched & b.gt_eligible).sum()),
                    "std (reference) pauses in the same meetings": int((std.split == split).sum())})
    out += ["## Detection", "", md(pd.DataFrame(det), "{:.1f}"), ""]
    bt = bob[bob.split == "test"]
    kinds = []
    for k, g in bt.assign(kind=np.where(bt.matched, "matched", bt.miss_kind)).groupby("kind"):
        kinds.append({"Bob-VAD pause kind (test)": k, "n": len(g), "recorder shift %": 100 * g.label.mean(),
                      "AUC vs recorder label": M.safe_auc(g), "mean p": g.p_shift.mean()})
    out += ["By kind (matched = an AMI onset within ±100 ms; early/late = 100-300 ms away; in_speech = AMI says "
            "the person is still talking; in_silence = AMI hears nobody):", "", md(pd.DataFrame(kinds)), ""]

    # ------------------------------------------------------------- sets
    bob["pause_ms_rec"] = bob["pause_ms"]
    rec = bob.copy()                                                  # recorder labels + recorder pause lengths
    gtl = bob[bob.matched & bob.gt_eligible].copy()                   # AMI labels on the pauses Bob found
    gtl["label"] = gtl["gt_label"].astype(int)
    gtl["pause_ms"] = np.where(gtl["label"] == 0, gtl["gt_pause_ms"], np.nan)
    gtl["key"] = gtl["meeting"] + ":" + gtl["human"] + ":" + gtl["gt_t"].round(4).astype(str)

    rows = []
    # headline reproduction on the standard clips
    te, va = std[std.split == "test"], std[std.split == "val"]
    rows.append(op_row("A. standard Bob-sim clips, reference onset (headline set), AMI labels", te, *HEADLINE, "report (fixed)"))
    th, f, _ = pick(va)
    rows.append(op_row("A. standard Bob-sim clips, reference onset (headline set), AMI labels", te, th, f, "val, re-picked"))
    # Bob-detected, recorder labels
    te, va = rec[rec.split == "test"], rec[rec.split == "val"]
    rows.append(op_row("B. Bob-VAD pauses (all), Bob-VAD cut, recorder labels + lengths", te, *HEADLINE, "report (fixed)"))
    th, f, bud = pick(va)
    res["B_pick"] = {"theta": th, "F": f, "val_budget": bud}
    rows.append(op_row("B. Bob-VAD pauses (all), Bob-VAD cut, recorder labels + lengths", te, th, f, "val Bob-VAD pauses"))
    # Bob-detected and matched, AMI labels
    te, va = gtl[gtl.split == "test"], gtl[gtl.split == "val"]
    rows.append(op_row("C. Bob-VAD pauses matched to AMI, Bob-VAD cut, AMI labels + lengths", te, *HEADLINE, "report (fixed)"))
    th, f, bud = pick(va)
    res["C_pick"] = {"theta": th, "F": f, "val_budget": bud}
    rows.append(op_row("C. Bob-VAD pauses matched to AMI, Bob-VAD cut, AMI labels + lengths", te, th, f, "val matched pauses"))

    # same replayed stream cut at the reference onset
    rc = None
    if (OUT / "preds_refcut.parquet").exists():
        rc = pd.read_parquet(OUT / "preds_refcut.parquet")
        spk = std.drop_duplicates(["session", "speaker_letter"]).set_index(["session", "speaker_letter"])["spk"]
        rc["spk"] = [spk.get((m, s), s) for m, s in zip(rc.meeting, rc.speaker_letter)]
        rc["decision_ms"] = 200.0
        rc["pause_ms"] = np.where(rc.label == 0, rc.pause_ms, np.nan)
        rc["key"] = rc["meeting"] + ":" + rc["speaker_letter"] + ":" + rc["onset"].round(4).astype(str)
        r200 = rc[(rc.cut_ms == 200) & (rc.split == "test")]
        rows.append(op_row("D. all AMI-eligible pauses, replayed stream cut at reference onset + 200, AMI labels",
                           r200, *HEADLINE, "report (fixed)"))
        r200m = r200[r200.key.isin(gtl.key)]
        rows.append(op_row("E. = C's pauses, replayed stream cut at reference onset + 200, AMI labels",
                           r200m, *HEADLINE, "report (fixed)"))
    opt = pd.DataFrame(rows)
    res["operating_points"] = opt.to_dict("records")
    out += ["## Operating points (test; 95% CIs from 1000 speaker resamples)", "",
            md(opt[[c for c in opt.columns if not c.startswith("_")]]), ""]

    # ------------------------------------------------------------- paired: what changes on the same pauses
    if rc is not None:
        te_g = gtl[gtl.split == "test"]
        pr = []
        r200 = rc[(rc.cut_ms == 200) & (rc.split == "test")]
        stdt = std[std.split == "test"]
        pr.append({"a": "standard clip (ref cut, per-clip Bob-sim draw)", "b": "replayed stream, ref cut",
                   **paired_auc(stdt, r200)})
        pr.append({"a": "replayed stream, ref cut", "b": "replayed stream, Bob-VAD cut (Bob's clip)",
                   **paired_auc(r200, te_g)})
        pr.append({"a": "standard clip (ref cut)", "b": "replayed stream, Bob-VAD cut (Bob's clip)",
                   **paired_auc(stdt, te_g)})
        pt = pd.DataFrame(pr)
        res["paired"] = pt.to_dict("records")
        out += ["## Paired AUC on the same pauses (AMI labels; Bob-found ∩ eligible for rows 2-3)", "", md(pt), ""]

        # cut sweep on the same stream, pauses that stay silent to +300 ms
        sw = rc[rc.split == "test"].copy()
        quiet = np.where(sw.label == 0, sw.pause_ms >= 300, (sw.gap_ms >= 300)) & (sw.next_other_ms >= 300)
        sw = sw[quiet]
        srows = []
        for c, g in sw.groupby("cut_ms"):
            srows.append({"cut (ms after reference onset)": c, "pauses": len(g), "AUC": M.safe_auc(g),
                          "mean p holds": g[g.label == 0].p_shift.mean(), "mean p shifts": g[g.label == 1].p_shift.mean(),
                          "share answered at θ=0.525, holds": (g[g.label == 0].p_shift >= HEADLINE[0]).mean(),
                          "share answered at θ=0.525, shifts": (g[g.label == 1].p_shift >= HEADLINE[0]).mean()})
        st = pd.DataFrame(srows)
        piv = sw.pivot_table(index="key", columns="cut_ms", values="p_shift")
        res["sweep"] = st.to_dict("records")
        out += ["## Cut-point sweep on the replayed stream (test pauses silent for ≥ 300 ms; same pauses at every cut)", "",
                md(st), "",
                f"Spearman of p across pauses, cut 100 vs 200: {piv[100].corr(piv[200], 'spearman'):.3f}; "
                f"200 vs 300: {piv[200].corr(piv[300], 'spearman'):.3f}; 100 vs 300: {piv[100].corr(piv[300], 'spearman'):.3f}", ""]
    (OUT / "analysis.md").write_text("\n".join(out))
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    print("\n".join(out))


if __name__ == "__main__":
    main()
