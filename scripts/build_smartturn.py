"""Download the Smart Turn v3.2 data and build data/manifests/smartturn.parquet.

    W="systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 taskset -c 0-5"
    $W uv run python scripts/build_smartturn.py download-test
    $W uv run python scripts/build_smartturn.py download-train --languages eng,spa --max-gb 6.5
    $W uv run python scripts/build_smartturn.py convert --workers 6

download-test   the full upstream test set (10 parquet shards, 4.8 GB) -> data/raw/smartturn/hf_test/
download-train  upstream train shards in order, one at a time; keeps only rows in --languages
                (audio bytes untouched) -> data/raw/smartturn/train_<langs>/, deletes each full
                shard after filtering, stops once the filtered files reach --max-gb.
convert         WAV clips (last 8 s) -> data/clips/smartturn/{test,train}/<uuid>.wav and the
                manifest; then touches data/manifests/smartturn.done.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from turntaking import data_smartturn as D  # noqa: E402
from turntaking.manifest import ROOT, validate  # noqa: E402

RAW = ROOT / "data/raw/smartturn"
CLIPS = ROOT / "data/clips/smartturn"
MANIFEST = ROOT / "data/manifests/smartturn.parquet"


def train_dir(languages: list[str]) -> Path:
    return RAW / f"train_{'-'.join(sorted(languages))}"


def http_download(repo: str, revision: str, filename: str, dst: Path) -> Path:
    """Plain resumable HTTPS download of a dataset file (the hub's Xet path stalled on this network)."""
    import urllib.request

    from huggingface_hub import hf_hub_url

    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".incomplete")
    url = hf_hub_url(repo, filename, repo_type="dataset", revision=revision)
    for attempt in range(30):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:  # server ignored the range: start over
                    f.truncate(0)
                shutil.copyfileobj(r, f, length=1 << 20)
            part.rename(dst)
            return dst
        except OSError as e:
            print(f"  retry {attempt + 1} for {filename}: {e}", flush=True)
            time.sleep(10)
    raise RuntimeError(f"download failed: {filename}")


def cmd_download_test(args) -> None:
    from concurrent.futures import ThreadPoolExecutor

    out = RAW / "hf_test"

    def one(name: str) -> None:
        t0 = time.time()
        p = http_download(D.TEST_REPO, D.TEST_REVISION, name, out / name)
        print(f"{name}: {p.stat().st_size / 1e6:.0f} MB, {time.time() - t0:.0f} s", flush=True)

    names = ["README.md", "LICENSE", *(f"data/train-{i:05d}-of-00010.parquet" for i in range(10))]
    with ThreadPoolExecutor(args.connections) as ex:
        list(ex.map(one, names))


def cmd_download_train(args) -> None:
    langs = args.languages.split(",")
    out = train_dir(langs)
    out.mkdir(parents=True, exist_ok=True)
    tmp = RAW / "_tmp_shard"
    budget = args.max_gb * 1e9
    for i in range(args.start, D.TRAIN_SHARDS):
        used = sum(f.stat().st_size for f in out.glob("*.parquet"))
        if used >= budget:
            print(f"budget reached: {used / 1e9:.2f} GB in {out}")
            break
        name = f"train-{i:05d}-of-{D.TRAIN_SHARDS:05d}.parquet"
        dst = out / name
        if dst.exists():
            continue
        t0 = time.time()
        src = http_download(D.TRAIN_REPO, D.TRAIN_REVISION, f"data/{name}", tmp / name)
        part = dst.with_suffix(".part")
        n = D.filter_shard(src, part, set(langs))
        part.rename(dst)
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"{name}: kept {n} rows, {dst.stat().st_size / 1e6:.0f} MB, {time.time() - t0:.0f} s", flush=True)
    used = sum(f.stat().st_size for f in out.glob("*.parquet"))
    print(f"train subset: {len(list(out.glob('*.parquet')))} shards, {used / 1e9:.2f} GB")


_VAD = None


def _convert_file(job: tuple[str, str, float]) -> list[dict]:
    global _VAD
    path, hf_split, val_frac = job
    if _VAD is None:
        _VAD = D.SileroVAD()
    return D.convert_rows(D.iter_rows(path), hf_split, CLIPS, ROOT, val_frac=val_frac, vad=_VAD)


def cmd_convert(args) -> None:
    jobs = [(str(p), "test", args.val_frac) for p in sorted((RAW / "hf_test/data").glob("*.parquet"))]
    if not args.test_only:
        for d in sorted(RAW.glob("train_*")):
            jobs += [(str(p), "train", args.val_frac) for p in sorted(d.glob("*.parquet"))]
    if not jobs:
        sys.exit("no parquet files found; run download-test / download-train first")
    print(f"converting {len(jobs)} parquet files with {args.workers} workers", flush=True)
    rows: list[dict] = []
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for k, part in enumerate(ex.map(_convert_file, jobs), 1):
            rows += part
            print(f"  [{k}/{len(jobs)}] {len(rows)} clips, {time.time() - t0:.0f} s", flush=True)
    df = D.finalize_manifest(rows)
    validate(df)
    out = Path(args.out) if args.out else MANIFEST
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.rename(out)
    print(df.groupby(["split", "language"]).agg(n=("id", "size"), shift_rate=("label", "mean")).to_string())
    print(f"wrote {out} ({len(df)} rows)")
    if out == MANIFEST and not args.no_done and not args.test_only:
        MANIFEST.with_suffix(".done").touch()
        print("touched", MANIFEST.with_suffix(".done"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download-test")
    p.add_argument("--connections", type=int, default=2, help="files downloaded in parallel")
    p = sub.add_parser("download-train")
    p.add_argument("--languages", default="eng,spa", help="ISO 639-3 codes, comma separated")
    p.add_argument("--max-gb", type=float, default=6.5, help="stop when the filtered subset reaches this size")
    p.add_argument("--start", type=int, default=0, help="first shard index")
    p = sub.add_parser("convert")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--no-done", action="store_true", help="don't touch smartturn.done")
    p.add_argument("--test-only", action="store_true", help="only the upstream test set (never touches .done)")
    p.add_argument("--out", help=f"manifest path (default {MANIFEST.relative_to(ROOT)})")
    args = ap.parse_args()
    {"download-test": cmd_download_test, "download-train": cmd_download_train, "convert": cmd_convert}[args.cmd](args)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
