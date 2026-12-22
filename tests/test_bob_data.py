"""Bob turn-capture JSONL -> manifest (turntaking.data_bob, scripts/build_bob_manifest.py)."""

from __future__ import annotations

import json
import math
import wave

import numpy as np
from turntaking import data_bob as B
from turntaking.manifest import validate


def pause(day, run, n, utt, label, t, pause_ms=None, text="", timer_ended=False, bob=False, session=""):
    return {"kind": "pause", "id": f"bob:{day}-{run}-{n:05d}", "source": "bob",
            "audio_path": f"clips/{day}-{run}-{n:05d}.wav", "label": label, "pause_ms": pause_ms,
            "decision_ms": 200.0, "speaker": "", "session": session, "language": "", "text": text,
            "day": day, "run": run, "utt": utt, "t_onset": t, "clip_s": 1.0, "utt_offset_s": -0.2,
            "timer_ended": timer_ended, "timer_ms": 700.0, "bob_answered": bob,
            "resolved_by": "bob" if bob else ("resume" if label == 0 else "window")}


def write_day(raw, day, rows):
    d = raw / day
    (d / "clips").mkdir(parents=True)
    with open(d / "pauses.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            if r["kind"] == "pause":
                with wave.open(str(d / r["audio_path"]), "wb") as w:
                    w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
                    w.writeframes(np.zeros(16000, np.int16).tobytes())
        f.write('{"kind": "pause", "id": "bob:cut sh')  # a line cut short by a crash


def test_build_joins_speakers_and_text_and_splits_by_day(tmp_path):
    raw = tmp_path / "data/raw/bob"
    write_day(raw, "2026-12-01", [
        pause("2026-12-01", "090000", 1, 1, 0, 100.0, pause_ms=420.0, text="So, I was"),
        pause("2026-12-01", "090000", 2, 1, 1, 101.0, timer_ended=True, bob=True, session="conv1"),
        {"kind": "utt_end", "day": "2026-12-01", "run": "090000", "utt": 1, "t": 101.7, "timer": True},
        {"kind": "utt_end", "day": "2026-12-01", "run": "090000", "utt": 2, "t": 110.0, "timer": True},
        {"kind": "heard", "day": "2026-12-01", "run": "090000", "t": 102.5, "text": "So, I was thinking. Bob?",
         "speaker": "Ana", "note": "", "overheard": False},
    ])
    write_day(raw, "2026-12-02", [pause("2026-12-02", "080000", 1, 1, 1, 200000.0, timer_ended=True)])

    df = B.build(raw, tmp_path, fractions=(1, 0, 1))
    validate(df, check_files=True, root=tmp_path)
    assert list(df["id"]) == ["bob:2026-12-01-090000-00001", "bob:2026-12-01-090000-00002",
                              "bob:2026-12-02-080000-00001"]
    hold, shift, later = (df.iloc[i] for i in range(3))
    assert hold["label"] == 0 and hold["pause_ms"] == 420.0 and math.isnan(shift["pause_ms"])
    assert hold["text"] == "so i was" and hold["text_raw"] == "So, I was"  # AMI style, no punctuation
    assert shift["text"] == "so i was thinking bob"  # the timer ended it here: the whole utterance
    assert hold["speaker"] == shift["speaker"] == "Ana" and later["speaker"] == ""  # never heard
    assert shift["session"] == "conv1" and hold["session"] == "2026-12-01-090000"
    assert bool(shift["bob_answered"]) and shift["audio_path"] == "data/raw/bob/2026-12-01/clips/2026-12-01-090000-00002.wav"
    assert list(df["split"]) == ["train", "train", "test"]  # whole days, earliest first


def test_everything_is_test_by_default(tmp_path):
    raw = tmp_path / "raw"
    write_day(raw, "2026-12-01", [pause("2026-12-01", "090000", 1, 1, 1, 100.0)])
    assert list(B.build(raw, tmp_path)["split"]) == ["test"]


def test_a_heard_line_goes_to_the_utterances_in_order(tmp_path):
    rows = [
        {"kind": "utt_end", "run": "r", "utt": 1, "t": 10.0},
        {"kind": "utt_end", "run": "r", "utt": 2, "t": 10.5},  # said before the first was heard
        {"kind": "heard", "run": "r", "t": 11.0, "text": "one", "speaker": "A"},
        {"kind": "heard", "run": "r", "t": 11.6, "text": "two", "speaker": "B"},
        {"kind": "utt_end", "run": "r", "utt": 3, "t": 20.0},  # never heard (dropped)
        {"kind": "utt_end", "run": "r", "utt": 4, "t": 60.0},
        {"kind": "heard", "run": "r", "t": 61.0, "text": "four", "speaker": "C"},
    ]
    got = {k: v["text"] for k, v in B.match_heard(rows).items()}
    assert got == {("r", 1): "one", ("r", 2): "two", ("r", 4): "four"}
