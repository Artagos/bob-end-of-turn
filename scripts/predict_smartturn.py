"""Zero-shot Smart Turn v3.2 predictions for a manifest.

    W="systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 taskset -c 0-5"
    $W uv run python scripts/predict_smartturn.py --manifest data/manifests/smartturn.parquet \
        --out data/preds/smartturn_v3__smartturn.parquet
    $W uv run python scripts/predict_smartturn.py --manifest ... --bench 200   # CPU latency only

Writes id, p_shift (= P(complete)). Clips are scored one at a time (batch 1, like smart-turn's
inference.py): the int8 model quantises activations per batch, so batching would change scores slightly.
--variant cpu (int8, default) or gpu (fp32, run here on CPU). Model names: smartturn_v3 / smartturn_v3_fp32.
"""

from __future__ import annotations

import os

# One BLAS/OpenMP thread per worker process: with the default, 6 workers oversubscribe the cores (3.5x slower).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path

import numpy as np
import pandas as pd

from turntaking.manifest import load_audio, load_manifest, resolve

_MODEL = None


def _init(variant: str, threads: int) -> None:
    global _MODEL
    from turntaking.models.smartturn import SmartTurnV3

    _MODEL = SmartTurnV3(variant=variant, intra_threads=threads)


def _load(path: str, cut_ms: float) -> np.ndarray:
    wav = load_audio(path)
    n = round(cut_ms * 16)  # 16 samples per ms
    return wav[: len(wav) - n] if 0 < n < len(wav) else wav


def _score(jobs: list[tuple[str, float]]) -> list[float]:
    return [_MODEL.predict_proba(_load(p, cut)) for p, cut in jobs]


def bench(paths: list[str], variant: str, threads: int) -> dict:
    """Per-clip CPU latency (feature extraction and ONNX run separately), batch 1."""
    from turntaking.models.smartturn import SmartTurnV3

    m = SmartTurnV3(variant=variant, intra_threads=threads)
    audios = [load_audio(p) for p in paths]
    for a in audios[:5]:  # warm-up
        m.predict_proba(a)
    fe, run = [], []
    for a in audios:
        t0 = time.perf_counter()
        x = m.features(a)
        t1 = time.perf_counter()
        m.run(x)
        t2 = time.perf_counter()
        fe.append(t1 - t0)
        run.append(t2 - t1)
    fe, run = np.array(fe) * 1000, np.array(run) * 1000
    tot = fe + run
    return {"variant": variant, "threads": threads, "n": len(audios),
            "features_ms_median": np.median(fe), "onnx_ms_median": np.median(run),
            "total_ms_median": np.median(tot), "total_ms_p90": np.percentile(tot, 90),
            "total_ms_mean": tot.mean()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", help="default data/preds/<model>__<source>.parquet")
    ap.add_argument("--variant", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--split", action="append", help="only these splits (repeatable); default all rows")
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--bench", type=int, default=0, help="only time N clips (1 thread and default threads)")
    ap.add_argument("--trim-silence-ms", type=float, help="cut trailing silence to at most this (uses decision_ms)")
    args = ap.parse_args()

    df = load_manifest(args.manifest)
    if args.split:
        df = df[df["split"].isin(args.split)]
    paths = [str(resolve(p)) for p in df["audio_path"]]
    # --trim-silence-ms N: drop trailing silence beyond N ms (per the manifest's decision_ms), to score the
    # clip as it would be at an N ms decision point. Default: the clip as is.
    if args.trim_silence_ms is not None:
        cuts = np.clip(df["decision_ms"].to_numpy(float) - args.trim_silence_ms, 0, None)
    else:
        cuts = np.zeros(len(df))

    if args.bench:
        rng = np.random.default_rng(0)
        sel = [paths[i] for i in rng.choice(len(paths), size=min(args.bench, len(paths)), replace=False)]
        rows = [bench(sel, args.variant, t) for t in (1, args.workers)]
        print(pd.DataFrame(rows).round(2).to_string(index=False))
        return

    model = "smartturn_v3" if args.variant == "cpu" else "smartturn_v3_fp32"
    if args.trim_silence_ms is not None:
        model += f"_trim{args.trim_silence_ms:.0f}"
    source = Path(args.manifest).stem
    out = Path(args.out or f"data/preds/{model}__{source}.parquet")
    jobs = list(zip(paths, cuts.tolist()))
    chunks = [jobs[i:i + args.chunk] for i in range(0, len(jobs), args.chunk)]
    probs: list[float] = []
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.variant, 1)) as ex:
        for k, part in enumerate(ex.map(_score, chunks), 1):
            probs += part
            if k % 20 == 0 or k == len(chunks):
                el = time.time() - t0
                print(f"  {len(probs)}/{len(paths)} clips, {el:.0f} s, "
                      f"{1000 * el * args.workers / len(probs):.1f} ms/clip/core", flush=True)
    pred = pd.DataFrame({"id": df["id"].to_numpy(), "p_shift": np.asarray(probs, dtype=float)})
    out.parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(out, index=False)
    y = df["label"].to_numpy()
    acc = ((pred["p_shift"].to_numpy() > 0.5).astype(int) == y).mean()
    print(f"wrote {out} ({len(pred)} rows); accuracy@0.5 over these rows = {acc:.4f}")


if __name__ == "__main__":
    main()
