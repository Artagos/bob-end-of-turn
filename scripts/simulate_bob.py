"""Make a "Bob-like" copy of a manifest: every clip through the Bob channel simulator.

    W="systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 taskset -c 15-19"
    $W uv run python scripts/simulate_bob.py --manifest data/manifests/smartturn.parquet \\
        --out-source smartturn_bobsim --split test --workers 5

Writes data/clips/<out-source>/<id>.wav and data/manifests/<out-source>.parquet: the same rows (labels,
splits, speakers, ...), with id = "<out-source>:<original id>" (ids must be unique across sources and
start with the source; `orig_id` keeps the original, so predictions can be joined), and `sim_*`
columns with each clip's channel draw. Assumptions: reports/bob_channel.md; code: turntaking.bob_channel.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import soundfile as sf
from turntaking.bob_channel import STAGES, BobChannel
from turntaking.manifest import ROOT, audio_file, load_audio, load_manifest, validate

_channel: BobChannel | None = None


def _init(kwargs: dict) -> None:
    global _channel
    _channel = BobChannel(**kwargs)


def _one(job: tuple[str, str, str]) -> dict:
    """(id, input wav, output wav) -> the clip's sim columns."""
    assert _channel is not None
    cid, src, dst = job
    y, p = _channel(load_audio(src), key=cid)
    sf.write(dst, y, 16000, subtype="PCM_16")
    return p.columns()


def safe_name(cid: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", cid)[-80:]
    return f"{stem}-{hashlib.sha1(cid.encode()).hexdigest()[:8]}.wav"


def span(v: str | None, default):
    """'1.0' -> 1.0 (fixed); '0.5,2' -> (0.5, 2.0) (random range); None -> default."""
    if v is None:
        return default
    parts = [float(x) for x in v.split(",")]
    return parts[0] if len(parts) == 1 else (parts[0], parts[1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-source", required=True, help="e.g. smartturn_bobsim")
    ap.add_argument("--split", choices=["train", "val", "test"], help="only this split")
    ap.add_argument("--limit", type=int, help="first N rows (after --split), for a quick look")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stages", default=",".join(STAGES), help=f"subset of {','.join(STAGES)} (ablations)")
    ap.add_argument("--distance", help="metres: fixed '1' or range '0.5,2' (default 0.5,2)")
    ap.add_argument("--snr", help="dB: fixed or range (default 5,25)")
    ap.add_argument("--rt60", help="seconds: fixed or range (default 0.3,0.7)")
    ap.add_argument("--noise", default="pink,hvac,babble", help="choices among pink,hvac,babble,file")
    ap.add_argument("--noise-dir", type=Path, help="WAVs of recorded noise (enables 'file')")
    ap.add_argument("--babble", type=int, default=24, help="clips of the manifest to draw babble from")
    ap.add_argument("--extend", action="store_true", help="keep the rows (and clips) already in the output "
                    "manifest, simulate only new ids; the babble pool is drawn from the rows that were there "
                    "before, so it is the same pool as the first run and old clips stay valid")
    args = ap.parse_args()

    out = args.out_source
    if not re.fullmatch(r"[a-z0-9_]+", out):
        raise SystemExit("--out-source: lower case letters, digits and _ only")
    df = load_manifest(args.manifest)
    if args.split:
        df = df[df["split"] == args.split]
    if args.limit:
        df = df.head(args.limit)
    if df.empty:
        raise SystemExit("no rows")

    path = ROOT / "data/manifests" / f"{out}.parquet"
    old = None
    if args.extend and path.exists():
        old = load_manifest(path)
        pool_df = df[df["id"].isin(set(old["orig_id"]))]
        df = df[~df["id"].isin(set(old["orig_id"]))]
        print(f"--extend: {len(old)} rows kept, {len(df)} new to simulate", flush=True)
        if df.empty:
            return
    else:
        pool_df = df

    stages = tuple(s for s in args.stages.split(",") if s)
    if unknown := set(stages) - set(STAGES):
        raise SystemExit(f"unknown stages {sorted(unknown)}")
    pool = pool_df.sample(min(args.babble, len(pool_df)), random_state=args.seed) if args.babble else df.head(0)
    babble = [load_audio(audio_file(r)) for _, r in pool.iterrows()]
    noise_files = [load_audio(p) for p in sorted(args.noise_dir.glob("*.wav"))] if args.noise_dir else []
    kwargs = dict(
        distance_m=span(args.distance, (0.5, 2.0)), snr_db=span(args.snr, (5.0, 25.0)),
        rt60_s=span(args.rt60, (0.3, 0.7)), noise=tuple(args.noise.split(",")), stages=stages,
        seed=args.seed, babble=babble, noise_files=noise_files,
    )

    clips = ROOT / "data/clips" / out
    clips.mkdir(parents=True, exist_ok=True)
    jobs = [(r["id"], str(audio_file(r)), str(clips / safe_name(r["id"]))) for _, r in df.iterrows()]
    t = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(kwargs,)) as ex:
        sims = list(ex.map(_one, jobs, chunksize=16))
    res = df.copy()
    res["orig_id"], res["orig_source"] = res["id"], res["source"]
    res["id"] = [f"{out}:{i}" for i in res["orig_id"]]
    res["source"] = out
    res["audio_path"] = [str(Path(dst).relative_to(ROOT)) for _, _, dst in jobs]
    res = pd.concat([res.reset_index(drop=True), pd.DataFrame(sims)], axis=1)
    if old is not None:
        res = pd.concat([old, res], ignore_index=True)
    res = validate(res, check_files=True)
    res.to_parquet(path, index=False)
    s = pd.DataFrame(sims)
    print(f"{len(res)} clips in {time.time() - t:.0f}s -> {path}")
    print(f"  opus {s['sim_opus_kbps'].mean():.1f} kbps mean" if "sim_opus_kbps" in s else "  (no opus stage)",
          f"| SNR {s['sim_snr_db'].mean():.1f} dB, distance {s['sim_distance_m'].mean():.2f} m, "
          f"RT60 {s['sim_rt60_s'].mean():.2f} s | noise {s['sim_noise'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
