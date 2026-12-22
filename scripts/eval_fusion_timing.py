"""Operational numbers with Bob's real timing: text is only there once speech-to-text has run.

    uv run python scripts/eval_fusion_timing.py --source ami_array --audio fu_audio_st_lgbm \
        --text fu_audio_asrp_st_lgbm [--text ...] --bootstrap 1000

Bob starts STT at 300 ms of silence (`listening.early_stt_ms`); the text is there 300 ms + STT time after the
pause onset. STT time: Bob's measured 760 ms per sentence (faster-whisper small int8, 8 CPU threads,
docs/features/fast-hearing.md), scaled per clip by its Whisper token count with the shape a + b * tokens
fitted on our own single-process timing run (data/asr/bench_<source>.parquet, scripts/run_asr.py --bench).
That run is on a shared, loaded laptop, so only its shape is used (the 30 s encoder is a fixed cost, tokens
add ~2-3 %), not its absolute seconds. Sensitivity: a constant 1060 ms STT (Bob's worst warm time in the
benchmark is 1.05 s) -> text at 1360 ms, and a what-if: 150 ms STT (an uncapped GPU, fast-hearing.md's estimate
of 0.1-0.2 s) -> text at 450 ms. Audio-only decisions happen at the 200 ms decision point.

Policies (θ per stage picked on val: lowest mean latency with interruptions <= the 700 ms timer's on val):
  ideal        the text model decides at 200 ms (what turntaking.eval reports, impossible for Bob)
  stt          the text model decides at 300 ms + STT
  stt_slow     the text model decides at 300 ms + 1060 ms (slow STT)
  stt_fast     the text model decides at 300 ms + 150 ms (what-if: fast GPU STT)
  audio        the audio model decides at 200 ms
  cascade      the audio model at 200 ms, then the text model at 300 ms + STT, then the fallback
Writes runs/fusion/timing_<source>.csv and prints a markdown table.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from turntaking import asr
from turntaking.eval import metrics as M
from turntaking.fusion import pick_thetas, staged_policy
from turntaking.manifest import ROOT, drop_leak, group_column, load_manifest


def stt_model(src: str) -> tuple[float, float, pd.DataFrame]:
    """Least squares seconds = a + b * n_tokens on the bench run with the most threads."""
    b = pd.read_parquet(asr.asr_path(src).with_name(f"bench_{src}.parquet"))
    b = b[b["threads"] == b["threads"].max()]
    A = np.c_[np.ones(len(b)), b["n_tokens"].to_numpy(float)]
    (a, k), *_ = np.linalg.lstsq(A, b["seconds"].to_numpy(float), rcond=None)
    return float(a), float(k), b


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--audio", action="append", required=True, help="audio-only model(s), decide at 200 ms")
    ap.add_argument("--text", action="append", required=True, help="text-using model(s)")
    ap.add_argument("--manifest", help="eval manifest (default data/fusion/manifest_<source>.parquet if present)")
    ap.add_argument("--stt-source", help="bench file of this source for the STT time model (default --source)")
    ap.add_argument("--fallback", type=float, default=1500)
    ap.add_argument("--early-stt-ms", type=float, default=300)
    ap.add_argument("--stt-ms", type=float, default=760, help="Bob's STT time for a typical clip")
    ap.add_argument("--stt-slow-ms", type=float, default=1060)
    ap.add_argument("--stt-fast-ms", type=float, default=150)
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()
    src, fb = args.source, args.fallback

    mpath = Path(args.manifest) if args.manifest else ROOT / "data" / "fusion" / f"manifest_{src}.parquet"
    if not mpath.exists():
        mpath = ROOT / "data" / "manifests" / f"{src}.parquet"
    man = drop_leak(load_manifest(mpath))
    a, k, bench = stt_model(args.stt_source or (src if asr.asr_path(src).with_name(f"bench_{src}.parquet").exists()
                                                else "ami_array"))
    cache = asr.load_cache(asr.asr_path(src))[["id", "n_tokens"]]
    man = man.merge(cache, on="id", how="left")
    ref = a + k * bench["n_tokens"].mean()
    man["t_stt"] = args.early_stt_ms + args.stt_ms * (a + k * man["n_tokens"].fillna(0)) / ref
    man["t_stt_slow"] = args.early_stt_ms + args.stt_slow_ms
    man["t_stt_fast"] = args.early_stt_ms + args.stt_fast_ms
    print(f"STT time shape ({len(bench)} clips, {int(bench['threads'].max())} threads, 1 process, loaded laptop): "
          f"{a:.3f} s + {1000 * k:.1f} ms/token, bench mean {bench['seconds'].mean():.3f} s -> scaled to "
          f"{args.stt_ms:.0f} ms at the bench mean; text available at mean {man['t_stt'].mean():.0f} ms "
          f"(median {man['t_stt'].median():.0f}) after onset")
    for name in args.audio + args.text:
        p = pd.read_parquet(ROOT / "data" / "preds" / f"{name}__{src}.parquet")
        man = man.merge(p.rename(columns={"p_shift": name}), on="id", how="left")
    val, test = man[man["split"] == "val"], man[man["split"] == "test"]
    budget = M.timer(val, 700)["interruption_rate"]
    groups = group_column(test)

    policies = []
    for am in args.audio:
        policies.append((f"audio: {am} @200", [(am, 200.0)]))
    for tm in args.text:
        policies.append((f"ideal: {tm} @200", [(tm, 200.0)]))
        policies.append((f"stt: {tm} @300+STT", [(tm, "t_stt")]))
        policies.append((f"stt_slow: {tm} @{args.early_stt_ms + args.stt_slow_ms:.0f}", [(tm, "t_stt_slow")]))
        policies.append((f"stt_fast: {tm} @{args.early_stt_ms + args.stt_fast_ms:.0f}", [(tm, "t_stt_fast")]))
        for am in args.audio:
            policies.append((f"cascade: {am} @200 → {tm} @300+STT", [(am, 200.0), (tm, "t_stt")]))
    rows = []
    for label, stages in policies:
        th = pick_thetas(val, stages, fb, budget, n_grid=40 if len(stages) == 1 else 25)
        st = [(c, t, w) for (c, w), t in zip(stages, th)]
        r = staged_policy(test, st, fb)
        r["timer_same_int"] = M.timer_latency_at(test, r["interruption_rate"])
        r["saving_ms"] = r["timer_same_int"] - r["latency_mean"]
        if args.bootstrap:
            def stat(d, st=st):
                q = staged_policy(d, st, fb)
                return [q["latency_mean"], q["interruption_rate"],
                        M.timer_latency_at(d, q["interruption_rate"]) - q["latency_mean"]]
            ci = M.bootstrap(test, stat, groups, args.bootstrap)
            r["latency_lo"], r["int_lo"], r["saving_lo"] = ci[0]
            r["latency_hi"], r["int_hi"], r["saving_hi"] = ci[1]
        rows.append({"policy": label, "thetas": [round(x, 3) for x in th]} | r)
    t700 = M.timer(test, 700)
    out = pd.DataFrame(rows)
    path = ROOT / "runs" / "fusion" / f"timing_{src}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"\n{src} test, fallback {fb:.0f} ms, θ picked on val for interruptions <= timer 700 on val "
          f"({100 * budget:.1f}%). Timer 700 on test: {100 * t700['interruption_rate']:.1f}% interruptions.\n")
    print("| policy | mean latency | interruptions | timer with same interruptions | saving vs that timer |")
    print("|---|---|---|---|---|")
    for r in out.itertuples():
        ci = (lambda lo, hi, f: f" ({f(lo)}–{f(hi)})") if args.bootstrap else (lambda *_: "")
        ms = lambda x: f"{x:.0f}"  # noqa: E731
        pc = lambda x: f"{100 * x:.1f}%"  # noqa: E731
        print(f"| {r.policy} | {ms(r.latency_mean)}{ci(getattr(r, 'latency_lo', 0), getattr(r, 'latency_hi', 0), ms)} | "
              f"{pc(r.interruption_rate)}{ci(getattr(r, 'int_lo', 0), getattr(r, 'int_hi', 0), pc)} | "
              f"{ms(r.timer_same_int)} | {ms(r.saving_ms)}{ci(getattr(r, 'saving_lo', 0), getattr(r, 'saving_hi', 0), ms)} |")


if __name__ == "__main__":
    main()
