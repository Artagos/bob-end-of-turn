"""Bob's own pauses (the brain's turn capture, docs/features/turn-capture.md in the repo) -> manifest.

The brain writes, per day, ``data/raw/bob/<day>/clips/<id>.wav`` and ``pauses.jsonl`` with three kinds
of rows:

* ``pause``: one example, already labelled (hold if the VAD heard speech again within 3 s before Bob
  spoke, shift otherwise), with the README columns plus extras (``timer_ended``, ``bob_answered``,
  ``utt``, ``run``, ``utt_offset_s``, ...). ``text`` is the early-hearing transcript of that pause
  (speech-to-text at onset + 300 ms of silence), when there was one.
* ``utt_end``: the listener ended utterance ``utt`` of brain run ``run`` at wall time ``t``.
* ``heard``: what the brain heard an utterance as, and whose voice it was (``speaker``), at ``t``.

`build` joins ``heard`` to utterances by time (the first unmatched utterance that ended at most
`MATCH_S` before it, in order, as the brain's intake keeps utterances in order), so each pause gets
``speaker`` and ``utt_text`` (the whole utterance: for a pause in the middle it includes words said
after the pause, so it is never a model input). For a pause where Bob's timer ended the utterance,
the whole utterance is the text so far, so it fills an empty ``text``.

``text`` follows the AMI convention: lower case, no punctuation (``text_raw`` keeps Whisper's).
``session``: the conversation id when Bob was in one, else ``<day>-<run>`` (one brain run).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from turntaking.manifest import ROOT, SPLITS, validate

RAW = ROOT / "data/raw/bob"
MATCH_S = 30.0


def read_rows(raw: Path) -> list[dict]:
    rows = []
    for f in sorted(Path(raw).glob("*/pauses.jsonl")):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:  # a line cut short by a crash: skip it
                continue
            row["_dir"] = f.parent
            rows.append(row)
    return rows


def match_heard(rows: list[dict]) -> dict[tuple[str, int], dict]:
    """(run, utt) -> the heard row for that utterance."""
    ends = sorted((r for r in rows if r.get("kind") == "utt_end"), key=lambda r: r["t"])
    heard = sorted((r for r in rows if r.get("kind") == "heard"), key=lambda r: r["t"])
    out: dict[tuple[str, int], dict] = {}
    by_run: dict[str, list[dict]] = {}
    for e in ends:
        by_run.setdefault(e["run"], []).append(e)
    for h in heard:
        waiting = by_run.get(h["run"], [])
        while waiting and h["t"] - waiting[0]["t"] > MATCH_S:  # too old: that utterance was never heard
            waiting.pop(0)
        if waiting and waiting[0]["t"] <= h["t"]:
            e = waiting.pop(0)
            out[(e["run"], e["utt"])] = h
    return out


def clean_text(text: str) -> str:
    words = (re.sub(r"[^a-z\-']", "", w.lower()) for w in str(text).split())
    return " ".join(w for w in words if w)


def build(raw: Path = RAW, root: Path = ROOT, fractions: tuple[float, float, float] = (0, 0, 1),
          group: str = "day") -> pd.DataFrame:
    """The manifest for every pause under ``raw``. Splits are by ``group`` (``day`` or ``session``) in
    time order: the earliest groups go to train, the latest to test. Default: everything is test
    (Bob's data is for evaluation)."""
    rows = read_rows(raw)
    heard = match_heard(rows)
    out = []
    for r in rows:
        if r.get("kind") != "pause":
            continue
        h = heard.get((r["run"], r["utt"]), {})
        text_raw = r.get("text") or ""
        utt_text = h.get("text", "")
        if not text_raw and r.get("timer_ended"):
            text_raw = utt_text  # the utterance ended in this pause: all of it was said before
        wav = Path(r["_dir"]) / r["audio_path"]
        try:
            audio_path = str(wav.resolve().relative_to(Path(root).resolve()))
        except ValueError:
            audio_path = str(wav.resolve())
        out.append({
            "id": r["id"], "source": "bob", "split": "", "audio_path": audio_path,
            "label": int(r["label"]), "pause_ms": np.nan if r.get("pause_ms") is None else float(r["pause_ms"]),
            "decision_ms": float(r["decision_ms"]), "speaker": r.get("speaker") or h.get("speaker", ""),
            "session": r.get("session") or f"{r['day']}-{r['run']}", "language": r.get("language", ""),
            "text": clean_text(text_raw), "text_raw": text_raw, "utt_text": utt_text,
            "conversation": r.get("session", ""), "day": r["day"], "run": r["run"], "utt": int(r["utt"]),
            "t_onset": float(r["t_onset"]), "clip_s": float(r["clip_s"]), "utt_offset_s": float(r["utt_offset_s"]),
            "timer_ended": bool(r["timer_ended"]), "timer_ms": float(r["timer_ms"]),
            "bob_answered": bool(r["bob_answered"]), "resolved_by": r["resolved_by"],
        })
    df = pd.DataFrame(out)
    if df.empty:
        return df
    df = df.sort_values("t_onset").reset_index(drop=True)
    df["split"] = time_split(df, group, fractions)
    return validate(df)


def time_split(df: pd.DataFrame, group: str, fractions: tuple[float, float, float]) -> pd.Series:
    """Whole groups (days or sessions), earliest first, cut by the fractions of groups."""
    first = df.groupby(group)["t_onset"].min().sort_values()
    groups = list(first.index)
    f = np.array(fractions, float) / sum(fractions)
    cuts = np.cumsum(f * len(groups)).round().astype(int)
    split_of = {g: SPLITS[min(int(np.searchsorted(cuts, i, side="right")), 2)] for i, g in enumerate(groups)}
    return df[group].map(split_of)
