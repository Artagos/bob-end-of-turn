"""Build the AMI end-of-turn manifests and clips.

    uv run python scripts/download_ami.py          # annotations + audio (FLAC) for AMI_MEETINGS
    uv run python scripts/build_ami.py              # pauses, labels, clips, manifests
    uv run python scripts/build_ami.py --max-per-meeting 400 --seed 0 --done

Per meeting: headset energies (cached in data/raw/ami/vad/<meeting>.npz) -> speech activity per speaker
(turntaking.data_ami.headset_activity) -> pauses + labels (derive_pauses) -> all pauses saved to
data/raw/ami/derived/pauses.parquet (uncapped, for the analysis) -> examples (filter + cap per meeting)
-> 8 s clips ending at onset + decision_ms from Array1-01 (source ami_array) and from the speaker's own
headset (source ami_headset), same example ids apart from the source prefix.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turntaking import data_ami as A  # noqa: E402
from turntaking.manifest import validate  # noqa: E402

RAW = ROOT / "data/raw/ami"
ANN = RAW / "annotations"
SR = 16000
CLIP_S = 8.0


def audio_path(meeting: str, channel: str) -> Path:
    return RAW / "audio" / meeting / f"{meeting}.{channel}.flac"


def meeting_energies(meeting: str, speakers: dict[str, A.SpeakerInfo]) -> dict[str, np.ndarray]:
    cache = RAW / "vad" / f"{meeting}.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k].astype(np.float32) for k in z.files}
    # float16 in the cache; round-trip here too so a fresh run and a cached run give identical labels
    db = {s: A.frame_db(audio_path(meeting, f"Headset-{info.channel}")).astype(np.float16) for s, info in speakers.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **db)
    return {k: v.astype(np.float32) for k, v in db.items()}


def meeting_pauses(meeting: str) -> tuple[pd.DataFrame, dict]:
    speakers = A.read_speakers(ANN / "corpusResources/meetings.xml", meeting)
    words = A.load_meeting_words(ANN, meeting)
    words = {s: w for s, w in words.items() if s in speakers}
    db = meeting_energies(meeting, speakers)
    speech, stats = A.headset_activity(db, words)
    pauses = A.derive_pauses(words, speech, meeting)
    df = pd.DataFrame([asdict(p) for p in pauses])
    df["split"] = A.SPLIT_OF[meeting]
    df["speaker_letter"] = df["speaker"]
    df["speaker"] = df["speaker_letter"].map(lambda s: speakers[s].global_name)
    df["headset"] = df["speaker_letter"].map(lambda s: f"Headset-{speakers[s].channel}")
    talk_s = {s: sum(e - b for b, e in A.merge_intervals(iv, A.MIN_PAUSE)) for s, iv in speech.items()}
    df["speaker_talk_s"] = df["speaker_letter"].map(talk_s)
    return df, stats


def cut(f: sf.SoundFile, end_s: float) -> np.ndarray:
    end = int(round(end_s * SR))
    start = max(0, end - int(CLIP_S * SR))
    end = min(end, f.frames)
    f.seek(start)
    return f.read(end - start, dtype="int16")


def build(args: argparse.Namespace) -> None:
    meetings = args.meetings or [m for ms in A.AMI_MEETINGS.values() for m in ms]
    all_pauses, examples = [], []
    for m in meetings:
        speakers = A.read_speakers(ANN / "corpusResources/meetings.xml", m)
        chans = ["Array1-01"] + [f"Headset-{s.channel}" for s in speakers.values()]
        missing = [c for c in chans if not audio_path(m, c).exists()]
        if missing:
            print(f"{m}: SKIPPED, audio missing: {missing}", flush=True)
            continue
        df, stats = meeting_pauses(m)
        all_pauses.append(df)
        print(f"{m}: {len(df)} pauses, shift {df.label.mean():.2f}, "
              + " ".join(f"{s}:{v['speech_db'] - v['noise_db']:.0f}dB" for s, v in stats.items()), flush=True)
        ex = df.copy()
        if not args.keep_overlap:
            ex = ex[~ex.overlap_at_onset]
        ex = ex[ex.onset >= args.min_onset_s]
        if args.max_per_meeting and len(ex) > args.max_per_meeting:
            rng = np.random.default_rng([args.seed, int.from_bytes(m.encode(), "little") % 2**32])  # per meeting
            ex = ex.iloc[np.sort(rng.choice(len(ex), args.max_per_meeting, replace=False))]
        examples.append(ex)
    pauses = pd.concat(all_pauses, ignore_index=True)
    out_dir = RAW / "derived"
    out_dir.mkdir(parents=True, exist_ok=True)
    pauses.to_parquet(out_dir / "pauses.parquet", index=False)
    ex = pd.concat(examples, ignore_index=True)
    ex["key"] = [f"{m}_{s}_{int(round(o * 1000)):07d}" for m, s, o in zip(ex.meeting, ex.speaker_letter, ex.onset)]
    assert not ex["key"].duplicated().any()
    if args.no_clips:
        print(ex.groupby("split").label.agg(["size", "mean"]))
        return
    decision = args.decision_ms / 1000.0
    rows = {"ami_array": [], "ami_headset": []}
    for m, g in ex.groupby("meeting", sort=False):
        files = {"ami_array": sf.SoundFile(audio_path(m, "Array1-01"))}
        for h in g.headset.unique():
            files[h] = sf.SoundFile(audio_path(m, h))
        for r in g.itertuples(index=False):
            for src, f in (("ami_array", files["ami_array"]), ("ami_headset", files[r.headset])):
                rel = Path("data/clips") / src / m / f"{r.key}.wav"
                p = ROOT / rel
                if not p.exists() or args.overwrite:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(p, cut(f, r.onset + decision), SR, subtype="PCM_16")
                rows[src].append({
                    "id": f"{src}:{r.key}", "source": src, "split": r.split, "audio_path": str(rel),
                    "label": int(r.label), "pause_ms": r.pause_ms, "decision_ms": float(args.decision_ms),
                    "speaker": r.speaker, "session": m, "language": "en", "text": r.text,
                    "onset_s": r.onset, "reason": r.reason, "gap_ms": r.gap_ms, "next_other_ms": r.next_other_ms,
                    "overlap_at_onset": bool(r.overlap_at_onset), "own_backchannel": bool(r.own_backchannel),
                    "backchannel_in_pause": bool(r.backchannel_in_pause), "spurt_ms": r.spurt_ms,
                    "floor_taker": r.floor_taker, "speaker_letter": r.speaker_letter, "channel": r.headset if src == "ami_headset" else "Array1-01",
                })
        for f in files.values():
            f.close()
        keep = {f"{k}.wav" for k in g.key}
        for src in rows:  # clips left over from an earlier run with other settings
            for old in (ROOT / "data/clips" / src / m).glob("*.wav"):
                if old.name not in keep:
                    old.unlink()
        print(f"{m}: {len(g)} clips x2", flush=True)
    mdir = ROOT / "data/manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    for src, rs in rows.items():
        df = validate(pd.DataFrame(rs), check_files=True, root=ROOT)
        df.to_parquet(mdir / f"{src}.parquet", index=False)
        print(src, df.groupby("split").label.agg(["size", "mean"]).to_string(), flush=True)
    if args.done:
        for src in rows:
            (mdir / f"{src}.done").touch()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meetings", nargs="*")
    ap.add_argument("--decision-ms", type=float, default=200.0)
    ap.add_argument("--max-per-meeting", type=int, default=0, help="random cap of examples per meeting (0: none)")
    ap.add_argument("--min-onset-s", type=float, default=0.0)
    ap.add_argument("--keep-overlap", action="store_true", help="keep pauses where someone else is talking at onset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-clips", action="store_true", help="only derive pauses (and the counts)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--done", action="store_true", help="touch data/manifests/ami_*.done at the end")
    build(ap.parse_args())


if __name__ == "__main__":
    main()
