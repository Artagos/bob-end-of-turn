"""Is it the words, or the fallback? Audio model at 200 ms + a fallback timer picked on val, vs the cascade.

    uv run --no-sync python scripts/fallback_tuning.py            # -> runs/fusion/fallback_<source>.csv + .md

The cascade (audio at 200 ms, then the ASR-text model at 300 ms + STT ≈ 1050 ms, then the 1500 ms fallback)
saved 115-224 ms vs a timer, but almost the same with any text model: at ~1050 ms few holds are still silent,
so the text stage mostly answers everything, i.e. it acts as a ~1050 ms timer. This script gives the audio-only
policy the same chance: the fallback F is picked on val (grid 700..1500 ms, each with its own θ for the 700 ms
timer's val interruption rate; the F with the lowest val latency wins), then scored once on test, with 95% CIs
from 1000 speaker resamples. Same manifests and leak filter as eval_fusion_timing.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from turntaking.eval import metrics as M
from turntaking.manifest import ROOT, drop_leak

GRID = list(range(700, 1501, 50))
MODELS = ["smartturn_ft_main_s0", "fu_audio_lr", "fu_audio_lgbm"]


def run(src: str, model: str) -> dict:
    man = pd.read_parquet(ROOT / "data" / "fusion" / f"manifest_{src}.parquet")
    p = pd.read_parquet(ROOT / "data" / "preds" / f"{model}__{src}.parquet")[["id", "p_shift"]]
    df = drop_leak(man.merge(p, on="id"))
    va, te = df[df.split == "val"], df[df.split == "test"]
    budget = M.timer(va, 700)["interruption_rate"]
    cands = []
    for f in GRID:
        th = M.theta_for_budget(va, f, budget)
        cands.append((M.policy(va, th, f)["latency_mean"], f, th))
    _, f, th = min(cands)
    r = M.policy(te, th, f)
    saved = M.timer_latency_at(te, r["interruption_rate"]) - r["latency_mean"]

    def stat(d):
        q = M.policy(d, th, f)
        return [q["latency_mean"], q["interruption_rate"], M.timer_latency_at(d, q["interruption_rate"]) - q["latency_mean"]]

    lo, hi = M.bootstrap(te, stat, te["speaker"], n=1000)
    return {"source": src, "model": model, "fallback_ms": f, "theta": th, "latency_mean": r["latency_mean"],
            "lat_lo": lo[0], "lat_hi": hi[0], "interruption_rate": r["interruption_rate"], "int_lo": lo[1],
            "int_hi": hi[1], "saved_ms": saved, "saved_lo": lo[2], "saved_hi": hi[2]}


def main() -> None:
    for src in ["ami_array", "ami_headset_bobsim", "ami_headset"]:
        rows = pd.DataFrame([run(src, m) for m in MODELS])
        out = ROOT / "runs" / "fusion" / f"fallback_{src}"
        rows.to_csv(out.with_suffix(".csv"), index=False)
        lines = [f"{src}: audio at 200 ms + fallback picked on val", "",
                 "| model | fallback | mean wait | interruptions | saved vs same-interruption timer |", "|---|---|---|---|---|"]
        for r in rows.itertuples():
            lines.append(f"| {r.model} | {r.fallback_ms} ms | {r.latency_mean:.0f} ({r.lat_lo:.0f}-{r.lat_hi:.0f}) | "
                         f"{r.interruption_rate:.1%} ({r.int_lo:.1%}-{r.int_hi:.1%}) | {r.saved_ms:+.0f} "
                         f"({r.saved_lo:+.0f} to {r.saved_hi:+.0f}) |")
        out.with_suffix(".md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines), "\n")


if __name__ == "__main__":
    main()
