"""Dry run of Bob's turn capture on AMI: ground truth for the replayed audio, and the comparison.

`scripts/replay_capture.py` plays long AMI audio through the brain's real `Listener` + `TurnCapture`
(the brain's own venv) and then uses this module (this venv) to check the recorder's automatic labels
against the AMI ground truth (`data/raw/ami/derived/pauses.parquet`, `turntaking.data_ami`).

Two set-ups (`Plan.condition`):

* ``array``: the far-field ``Array1-01`` channel of a whole meeting, Bob never talks. Every voice in the
  room is in the audio; the recorder can't tell them apart (any voice within 3 s = hold).
* ``headset_sim``: one participant's close-talk headset through the Bob channel simulator
  (`turntaking.bob_channel`): that participant is "the human talking to Bob", and **every other
  participant's non-backchannel talk plays Bob's part** (``robot_speaking`` = True, half duplex: the
  listener skips the VAD while Bob talks, as with the stock firmware). This is the one-on-one case.

Ground truth per AMI pause (onset = end of a talk spurt, from the headset VAD of `data_ami`):

* ``label``: AMI's own (hold = the same speaker resumes within 3 s before anyone else takes the floor).
* ``ideal_label`` / ``ideal_ms``: what a recorder with a *perfect* VAD would say, given its rule
  (array: any voice within 3 s; headset_sim: the speaker resumes within 3 s before "Bob" talks). The
  gap between ``label`` and ``ideal_label`` is the rule's fault; the gap between ``ideal_label`` and
  the recorder's label is the VAD's.
* ``detectable``: the room (array) / the speaker and "Bob" (headset_sim) are silent for the 200 ms
  after the onset, so a pause example is possible at all.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from turntaking import data_ami as A
from turntaking.manifest import ROOT

RAW = ROOT / "data/raw/ami"
ANN = RAW / "annotations"
DECISION_S = 0.200
WINDOW_S = 3.0
TOL_S = 0.100  # a recorder pause matches an AMI pause if the onsets are this close


# ---------------------------------------------------------------- AMI activity


@dataclass
class Meeting:
    name: str
    speakers: dict[str, A.SpeakerInfo]               # letter -> info
    words: dict[str, list[A.Word]]                  # letter -> words
    spurts: dict[str, list[A.Spurt]]                # letter -> talk spurts (gaps < 200 ms merged)
    pauses: pd.DataFrame = field(default_factory=pd.DataFrame)  # pauses.parquet rows of this meeting


def load_meeting(name: str, raw: Path = RAW) -> Meeting:
    """Speakers, words and talk spurts exactly as `scripts/build_ami.py` derived them (cached energies)."""
    ann = raw / "annotations"
    speakers = A.read_speakers(ann / "corpusResources/meetings.xml", name)
    words = {s: w for s, w in A.load_meeting_words(ann, name).items() if s in speakers}
    z = np.load(raw / "vad" / f"{name}.npz")
    db = {k: z[k].astype(np.float32) for k in z.files}
    speech, _ = A.headset_activity(db, words)
    spurts = {s: A.make_spurts(w, speech.get(s), s) for s, w in words.items()}
    p = pd.read_parquet(raw / "derived/pauses.parquet")
    return Meeting(name, speakers, words, spurts, p[p["meeting"] == name].reset_index(drop=True))


def robot_intervals(m: Meeting, human: str) -> list[tuple[float, float]]:
    """headset_sim: when "Bob" talks = every other participant's non-backchannel spurt."""
    iv = [(s.start, s.end) for o, ss in m.spurts.items() if o != human for s in ss if not s.backchannel]
    return A.merge_intervals(iv)


def word_list(m: Meeting, letters: list[str] | None = None) -> list[tuple[float, float, str, str]]:
    """(start, end, word, global speaker name) of the given speakers, for the mock speech-to-text."""
    out = [(w.start, w.end, w.text, m.speakers[s].global_name)
           for s, ws in m.words.items() if letters is None or s in letters for w in ws]
    return sorted(out)


def _next_start(starts: list[float], t: float) -> float:
    k = bisect.bisect_right(starts, t + 1e-6)
    return starts[k] if k < len(starts) else math.inf


def _covers(iv: list[tuple[float, float]], a: float, b: float) -> bool:
    """Any interval overlaps (a, b)."""
    starts = [s for s, _ in iv]
    k = bisect.bisect_left(starts, b)
    return any(e > a for _, e in iv[max(0, k - 50): k])


def ground_truth(m: Meeting, condition: str, human: str = "") -> pd.DataFrame:
    """The AMI pauses that matter for this replay, with ``ideal_label`` / ``ideal_ms`` / ``detectable``
    (see the module docstring). ``t`` = onset in seconds from the start of the audio."""
    p = m.pauses.copy()
    if condition == "headset_sim":
        p = p[p["speaker_letter"] == human].copy()
    p["t"] = p["onset"]
    everyone = A.merge_intervals([(s.start, s.end) for ss in m.spurts.values() for s in ss])
    if condition == "array":
        starts = sorted(s.start for ss in m.spurts.values() for s in ss)
        nxt = np.array([_next_start(starts, t) for t in p["t"]])
        p["ideal_ms"] = (nxt - p["t"].to_numpy()) * 1000
        p["ideal_label"] = (p["ideal_ms"] > WINDOW_S * 1000).astype(int)
        p["detectable"] = [not _covers(everyone, t, t + DECISION_S) for t in p["t"]]
    else:
        robot = robot_intervals(m, human)
        rstarts = [s for s, _ in robot]
        own = sorted(s.start for s in m.spurts[human])
        nxt_own = np.array([_next_start(own, t) for t in p["t"]])
        nxt_bob = np.array([0.0 if _covers(robot, t - 1e-3, t + 1e-3) else _next_start(rstarts, t) for t in p["t"]])
        t = p["t"].to_numpy()
        hold = (nxt_own - t <= WINDOW_S) & (nxt_own < nxt_bob)
        p["ideal_label"] = (~hold).astype(int)
        p["ideal_ms"] = np.where(hold, (nxt_own - t) * 1000, np.nan)
        p["detectable"] = [not _covers(robot, x, x + DECISION_S) for x in t]
    p["eligible"] = ~p["overlap_at_onset"] & ~(p["next_other_ms"] < DECISION_S * 1000)  # the manifest's examples
    return p.reset_index(drop=True)


# ---------------------------------------------------------------- matching


def match(rec_t: np.ndarray, gt_t: np.ndarray, tol: float = TOL_S) -> list[tuple[int, int]]:
    """One-to-one pairs (recorder index, ground-truth index) with |onset difference| <= tol,
    closest pairs first."""
    order = np.argsort(gt_t)
    g = np.asarray(gt_t)[order]
    cands = []
    for i, t in enumerate(rec_t):
        lo, hi = np.searchsorted(g, t - tol), np.searchsorted(g, t + tol, side="right")
        cands += [(abs(g[k] - t), i, int(order[k])) for k in range(lo, hi)]
    cands.sort()
    used_r, used_g, pairs = set(), set(), []
    for _, i, j in cands:
        if i not in used_r and j not in used_g:
            used_r.add(i), used_g.add(j)
            pairs.append((i, j))
    return sorted(pairs)


def compare(rec: pd.DataFrame, gt: pd.DataFrame, m: Meeting, tol: float = TOL_S) -> pd.DataFrame:
    """``rec``: the recorder's pauses of one replay (manifest rows with ``t`` = onset in s from the
    start of the audio). Returns ``rec`` with the matched ground truth (``gt_*`` columns, NaN when
    unmatched) and, for unmatched ones, ``miss_kind``: ``late``/``early`` (an AMI onset within
    300 ms), ``in_speech`` (AMI says someone is talking: a VAD dropout), ``in_silence`` (AMI hears
    nobody: noise or a voice AMI didn't transcribe)."""
    rec = rec.reset_index(drop=True).copy()
    pairs = match(rec["t"].to_numpy(), gt["t"].to_numpy(), tol)
    cols = ["label", "ideal_label", "ideal_ms", "gap_ms", "pause_ms", "reason", "speaker", "eligible",
            "detectable", "backchannel_in_pause", "own_backchannel", "t"]
    for c in cols:
        rec["gt_" + c] = pd.Series([None] * len(rec), dtype=object)
    for i, j in pairs:
        for c in cols:
            rec.at[i, "gt_" + c] = gt.at[j, c]
    rec["matched"] = rec["gt_t"].notna()
    everyone = A.merge_intervals([(s.start, s.end) for ss in m.spurts.values() for s in ss])
    gts = np.sort(gt["t"].to_numpy())
    kinds = []
    for r in rec.itertuples():
        if r.matched:
            kinds.append("")
            continue
        k = np.searchsorted(gts, r.t)
        near = [gts[x] for x in (k - 1, k) if 0 <= x < len(gts)]
        d = min(near, key=lambda x: abs(x - r.t)) - r.t if near else math.inf
        if abs(d) <= 0.3:
            kinds.append("late" if d < 0 else "early")
        elif _covers(everyone, r.t, r.t + 0.032):
            kinds.append("in_speech")
        else:
            kinds.append("in_silence")
    rec["miss_kind"] = kinds
    for c in ("gt_label", "gt_ideal_label"):
        rec[c] = pd.to_numeric(rec[c])
    for c in ("gt_ideal_ms", "gt_gap_ms", "gt_pause_ms", "gt_t"):
        rec[c] = pd.to_numeric(rec[c], errors="coerce").astype(float)
    return rec


def recall(gt: pd.DataFrame, rec: pd.DataFrame, tol: float = TOL_S) -> pd.Series:
    """Per ground-truth pause: found by the recorder (onset within tol)."""
    pairs = match(rec["t"].to_numpy(), gt["t"].to_numpy(), tol)
    found = np.zeros(len(gt), bool)
    for _, j in pairs:
        found[j] = True
    return pd.Series(found, index=gt.index)


def confusion(y_true: pd.Series, y_pred: pd.Series) -> pd.DataFrame:
    """Rows = truth, columns = recorder; hold/shift counts."""
    names = {0: "hold", 1: "shift"}
    t = pd.crosstab(y_true.map(names), y_pred.map(names)).reindex(index=["hold", "shift"], columns=["hold", "shift"])
    return t.fillna(0).astype(int)


def kappa(y_true: pd.Series, y_pred: pd.Series) -> float:
    a, b = np.asarray(y_true, int), np.asarray(y_pred, int)
    if not len(a):
        return math.nan
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else math.nan
