"""Bob's own pauses (turn capture in the brain) -> data/manifests/bob.parquet.

    uv run python scripts/build_bob_manifest.py                      # everything -> split "test"
    uv run python scripts/build_bob_manifest.py --fractions 0.6,0.2,0.2 --group day

Reads data/raw/bob/<day>/pauses.jsonl (+ clips/), written by the brain when `turn_capture.enabled`
is on (docs/features/turn-capture.md in the repo). Clips are used in place (audio_path points into
data/raw/bob). Splits are by whole days (or sessions), in time order. See turntaking.data_bob.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from turntaking import data_bob as B
from turntaking.manifest import ROOT, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=B.RAW, help="turn capture folder (default data/raw/bob)")
    ap.add_argument("--out", type=Path, default=ROOT / "data/manifests/bob.parquet")
    ap.add_argument("--fractions", default="0,0,1", help="train,val,test fractions of groups (default: all test)")
    ap.add_argument("--group", choices=["day", "session"], default="day", help="split unit")
    args = ap.parse_args()

    fractions = tuple(float(x) for x in args.fractions.split(","))
    if len(fractions) != 3 or sum(fractions) <= 0:
        raise SystemExit("--fractions needs three numbers, e.g. 0.6,0.2,0.2")
    df = B.build(args.raw, ROOT, fractions, args.group)
    if df.empty:
        raise SystemExit(f"no pauses under {args.raw} (is turn_capture.enabled on in config.yaml?)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"{len(df)} pauses, {df['day'].nunique()} day(s), {(df['label'] == 0).sum()} holds, "
          f"{(df['label'] == 1).sum()} shifts ({df['bob_answered'].sum()} answered by Bob), "
          f"timer ended {df['timer_ended'].sum()}, speaker known {(df['speaker'] != '').sum()} -> {args.out}")
    print(summary(df).to_string())


if __name__ == "__main__":
    main()
