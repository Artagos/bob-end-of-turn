"""Transcribe every clip of a source with Bob's faster-whisper settings; WER against the manual text.

    W="systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 taskset -c 10-15"
    $W uv run python scripts/run_asr.py --source ami_array --bench 50            # timing, 1 process x 6 threads
    $W uv run python scripts/run_asr.py --source ami_array --workers 3 --threads 2
    $W uv run python scripts/run_asr.py --source ami_array --wer                 # WER only (from the cache)

Cache: data/asr/<source>.parquet (id, asr_text, avg_logprob, no_speech_prob, seconds, n_tokens); re-running
only transcribes missing ids. `seconds` is the wall time of that clip in its worker: with several workers
sharing the cores it is slower than Bob's single 8-thread run, so the STT delay for the operational numbers
comes from --bench (one process, all threads), saved in data/asr/bench_<source>.parquet.
Budget plan: data/asr/plan.json ({"<source>": {"<split>": max clips}}) caps how many clips of each split are
transcribed (a random subset, random_state 0, the same examples in every AMI source since the manifests share
row order). It is read at start-up, so a running driver picks it up at its next step. The full run (3 sources x
7561 clips) would take ~20 h on 6 shared cores.
--wer writes data/asr/wer_<source>.json: WER vs the manifest `text` (the turn so far, can start before the
8 s clip) and vs the speaker's manual words inside the clip window (AMI only, the fair reference).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402

from turntaking import asr  # noqa: E402
from turntaking.manifest import ROOT, load_audio, load_manifest, resolve  # noqa: E402

_TR: asr.Transcriber | None = None


def _init(threads: int, device: str = "cpu", compute_type: str = "int8") -> None:
    global _TR
    _TR = asr.Transcriber(asr.AsrConfig(cpu_threads=threads, device=device, compute_type=compute_type))
    _TR.model  # load now


def _work(jobs: list[tuple[str, str]]) -> list[dict]:
    out = []
    for id_, path in jobs:
        try:
            r = _TR.transcribe(load_audio(path))
        except Exception as e:  # one broken clip must not stop the run
            print(f"asr error {id_}: {e}", flush=True)
            r = {"asr_text": "", "avg_logprob": np.nan, "no_speech_prob": np.nan, "seconds": np.nan, "n_tokens": 0}
        out.append({"id": id_} | r)
    return out


def bench(man: pd.DataFrame, n: int, threads: int, out: Path) -> pd.DataFrame:
    """Bob-like timing: one process, `threads` threads, clips one after the other (after 3 warm-ups)."""
    sel = man.sample(min(n, len(man)), random_state=0)
    tr = asr.Transcriber(asr.AsrConfig(cpu_threads=threads))
    t = time.perf_counter()
    tr.model
    print(f"model load {time.perf_counter() - t:.1f} s")
    for p in sel["audio_path"].head(3):
        tr.transcribe(load_audio(resolve(p)))
    rows = []
    for r in sel.itertuples():
        rows.append({"id": r.id, "threads": threads} | tr.transcribe(load_audio(resolve(r.audio_path))))
    b = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        b = pd.concat([pd.read_parquet(out), b], ignore_index=True).drop_duplicates(["id", "threads"], keep="last")
    b.to_parquet(out, index=False)
    s = b[b["threads"] == threads]["seconds"]
    print(f"bench {len(s)} clips, {threads} threads: mean {s.mean():.3f} s, median {s.median():.3f}, "
          f"p90 {s.quantile(.9):.3f}; tokens mean {b['n_tokens'].mean():.1f}")
    return b


def wer_report(src: str, man: pd.DataFrame, cache: pd.DataFrame) -> dict:
    d = man.merge(cache, on="id")
    res = {"source": src, "n_clips": len(d)}
    for split in ("all", "train", "val", "test"):
        part = d if split == "all" else d[d["split"] == split]
        if len(part):
            res[f"vs_manifest_text_{split}"] = asr.wer(part["text"].tolist(), part["asr_text"].tolist())
    if {"onset_s", "speaker_letter", "session"} <= set(d.columns):
        refs = window_refs(d)
        d = d.assign(win_ref=refs)
        for split in ("all", "train", "val", "test"):
            part = d if split == "all" else d[d["split"] == split]
            if len(part):
                res[f"vs_window_{split}"] = asr.wer(part["win_ref"].tolist(), part["asr_text"].tolist())
                res[f"vs_window_nofill_{split}"] = asr.wer(part["win_ref"].tolist(), part["asr_text"].tolist(),
                                                           drop_fillers=True)
        out = asr.asr_path(src).with_name(f"winref_{src}.parquet")
        d[["id", "win_ref"]].to_parquet(out, index=False)
    res["empty_asr_share"] = float((d["asr_text"].str.strip() == "").mean())
    res["seconds_mean_bulk"] = float(d["seconds"].mean())
    return res


def window_refs(d: pd.DataFrame) -> list[str]:
    """Manual words of the pausing speaker inside each clip's time window (AMI)."""
    from turntaking.data_ami import load_meeting_words

    ann = ROOT / "data" / "raw" / "ami" / "annotations"
    words = {}
    refs = []
    for r in d.itertuples():
        if r.session not in words:
            words[r.session] = load_meeting_words(ann, r.session)
        end = r.onset_s + r.decision_ms / 1000
        dur = sf.info(str(resolve(r.audio_path))).duration
        refs.append(asr.window_reference(words[r.session].get(r.speaker_letter, []), end - dur, end))
    return refs


def subset(man: pd.DataFrame, limit: int | None, caps: dict) -> pd.DataFrame:
    """Per split, a random subset of min(limit, cap) clips (random_state 0: same rows for every AMI source)."""
    parts = []
    for split, g in man.groupby("split", sort=False):
        n = min(len(g), limit or len(g), caps.get(split, len(g)))
        parts.append(g.sample(n, random_state=0))
    return pd.concat(parts) if parts else man.iloc[:0]


def plan_caps(src: str) -> dict:
    p = asr.asr_path(src).with_name("plan.json")
    return json.loads(p.read_text()).get(src, {}) if p.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", required=True)
    ap.add_argument("--split", action="append", help="only these splits (default all)")
    ap.add_argument("--limit", type=int, help="per source: a random subset of this many clips per split")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2, help="CTranslate2 threads per worker")
    ap.add_argument("--chunk", type=int, default=240)
    ap.add_argument("--bench", type=int, default=0, help="only time N clips in one process (--threads)")
    ap.add_argument("--wer", action="store_true", help="only compute WER from the cache")
    ap.add_argument("--device", default="cpu", help="cpu (Bob's setting) or cuda (same model and decoding "
                    "options, for bulk transcription; timing always comes from a CPU --bench)")
    ap.add_argument("--compute-type", default=None, help="default int8 on cpu, int8_float16 on cuda")
    ap.add_argument("--cache", help="write to this cache instead of data/asr/<source>.parquet (GPU/CPU check)")
    args = ap.parse_args()
    ctype = args.compute_type or ("int8_float16" if args.device == "cuda" else "int8")

    for src in args.source:
        man = load_manifest(ROOT / "data" / "manifests" / f"{src}.parquet")
        if args.split:
            man = man[man["split"].isin(args.split)]
        path = Path(args.cache) if args.cache else asr.asr_path(src)
        if args.bench:
            bench(man, args.bench, args.threads, path.with_name(f"bench_{src}.parquet"))
            continue
        if args.wer:
            res = wer_report(src, man, asr.load_cache(path))
            path.with_name(f"wer_{src}.json").write_text(json.dumps(res, indent=2))
            print(json.dumps(res, indent=2))
            continue
        caps = plan_caps(src)
        if args.limit or caps:
            man = subset(man, args.limit, caps)
            if caps:
                print(f"{src}: budget plan caps {caps}", flush=True)
        if man.empty:
            print(f"{src}: nothing to do under the budget plan", flush=True)
            continue
        jobs = [(r.id, str(resolve(r.audio_path))) for r in man.itertuples()]
        print(f"{src}: {len(jobs)} clips ({len(asr.todo_ids(man, asr.load_cache(path)))} to do), "
              f"{args.workers} workers x {args.threads} threads on {args.device}/{ctype}", flush=True)
        with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads, args.device, ctype)) as ex:
            def many(js):
                parts = [js[i::args.workers] for i in range(args.workers)]
                return [r for part in ex.map(_work, parts) for r in part]
            asr.run_cache(jobs, path, many, chunk=args.chunk, log=lambda s: print(s, flush=True))
        print(f"-> {path}")


if __name__ == "__main__":
    main()
