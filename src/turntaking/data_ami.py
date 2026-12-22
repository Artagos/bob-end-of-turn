"""AMI Meeting Corpus -> end-of-turn examples (pause -> shift/hold).

Data: AMI public manual annotations v1.6.2 (CC BY 4.0): words/<meeting>.<A-E>.words.xml (words with start/end
times per speaker) and corpusResources/meetings.xml (speaker letter -> headset channel, global speaker id).
Audio from the AMI mirror (scripts/download_ami.py). Everything is built by scripts/build_ami.py.

Why the headset audio is needed for the labels: the manual word times are contiguous inside a transcriber
segment (97% of consecutive word gaps are exactly 0; the silence is absorbed into the word durations), so
the word times alone only show pauses at segment boundaries. We therefore take each speaker's speech
activity from their close-talk headset, restricted to (padded) regions where the transcript says that
speaker is talking, with a crosstalk check against the other headsets (see `headset_activity`). Without
audio (`speech_by_speaker=None`) the word spans are used directly (tests, quick looks).

Definitions (reasoning in reports/ami.md):

* speech of a speaker: activity intervals, merged when the gap between them is < MIN_PAUSE (200 ms). Each
  merged interval is a *talk spurt*; words are assigned to the spurt they overlap most.
* pause: the gap after a spurt (>= 200 ms by construction), including the end of the speaker's last spurt.
  The pause onset is the end of the spurt.
* backchannel: a spurt of < 1 s, <= 3 words, all in BACKCHANNEL_WORDS ("yeah", "mm-hmm", "okay", ...).
  Backchannels by others do NOT take the floor.
* floor taken: a non-backchannel spurt of another speaker overlaps the pause window
  [onset, min(resume, onset + MAX_HOLD)) by at least FLOOR_MIN_OVERLAP (100 ms). That includes talk that
  started before the onset and is still going on (`overlap_at_onset`).
* label: hold (0) if the same speaker resumes within MAX_HOLD (3 s) and nobody took the floor first;
  shift (1) otherwise. pause_ms = resume - onset (the real silence) for holds, NaN for shifts.
* text: the speaker's words of the current turn so far (spurts since the speaker's last shift), last
  MAX_TEXT_WORDS words, no punctuation (a "." or "?" token would leak the label).
"""

from __future__ import annotations

import bisect
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Standard AMI "Full-corpus-ASR" partition (https://groups.inf.ed.ac.uk/ami/corpus/datasets.shtml):
# train = SA, dev = SB, eval = SC; speakers never cross partitions. We use a subset: the b/c meeting of as
# many speaker groups (series) as possible, across the three sites (ES Edinburgh, IS IDIAP, TS TNO).
# AMI_MEETINGS is what the released manifests were built from: the 12 meetings whose audio we got before the
# AMI mirror started answering 503 to every request (2026-12-10). AMI_MEETINGS_PLANNED_EXTRA were planned
# too; to extend, download them (scripts/download_ami.py <meetings>) and add them here.
AMI_MEETINGS: dict[str, list[str]] = {
    "train": ["ES2002b", "ES2003b", "ES2005b", "ES2012b", "IS1006b", "IS1007c"],
    "val": ["ES2011b", "IS1008b", "IS1008c"],  # from AMI dev (SB)
    "test": ["ES2004b", "IS1009b", "TS3003c"],  # from AMI eval (SC)
}
# Added 2026-12-20 (mirror back): every other meeting of the dev and eval speaker groups already in val/test, so
# val/test grow without new speakers crossing into train; train (and every model trained on it) is unchanged.
AMI_MEETINGS_EXTRA_EVAL: dict[str, list[str]] = {
    "val": ["ES2011a", "ES2011c", "ES2011d", "IS1008a", "IS1008d", "TS3004a", "TS3004b", "TS3004c", "TS3004d"],
    "test": ["ES2004a", "ES2004c", "ES2004d", "IS1009a", "IS1009c", "IS1009d", "TS3003a", "TS3003b", "TS3003d",
             "EN2002a", "EN2002b", "EN2002c", "EN2002d"],
}
for _s, _ms in AMI_MEETINGS_EXTRA_EVAL.items():
    AMI_MEETINGS[_s] = AMI_MEETINGS[_s] + _ms
AMI_MEETINGS_PLANNED_EXTRA: dict[str, list[str]] = {
    "train": ["ES2006c", "ES2008c", "ES2010c", "ES2013c", "ES2015c", "IS1000b", "IS1003b", "IS1004c",
              "TS3008c", "TS3009b", "TS3011b", "TS3012c"],
    "val": [],  # TS3004c, ES2004c: now in AMI_MEETINGS_EXTRA_EVAL
    "test": [],
}
SPLIT_OF = {m: s for d in (AMI_MEETINGS, AMI_MEETINGS_PLANNED_EXTRA) for s, ms in d.items() for m in ms}

MIN_PAUSE = 0.200  # s: silence this long inside a speaker's speech is a pause
MAX_HOLD = 3.0  # s: the speaker must resume within this to be a hold
FLOOR_MIN_OVERLAP = 0.100  # s: other-speaker speech needed inside the pause window to take the floor
BACKCHANNEL_MAX_DUR = 1.0  # s
BACKCHANNEL_MAX_WORDS = 3
MAX_TEXT_WORDS = 30

# A spurt made only of these words (and short) is a backchannel / acknowledgement, not a bid for the floor.
# "no", "so", "well" are left out on purpose: a lone "no" usually answers a question (takes the floor) and
# "so" / "well" usually start a turn.
BACKCHANNEL_WORDS = {
    "yeah", "yes", "yep", "yup", "yeh", "mm", "mm-hmm", "mm-mm", "mmm", "hmm", "hm", "mhm", "uh-huh", "uh",
    "um", "huh", "oh", "ah", "aha", "ooh", "okay", "ok", "right", "alright", "sure", "true", "exactly", "cool",
    "wow", "great", "really", "nice", "fine",
}

# Headset voice activity (see headset_activity).
HOP = 0.010  # s, frame hop of the energy envelope
WIN = 0.025  # s, frame length
WORD_PAD = 0.05  # s: activity is only allowed within the speaker's word spans padded by this
REL_THRESHOLD = 0.35  # active if dB > noise + REL_THRESHOLD * (speech level - noise)
XTALK_MARGIN_DB = 6.0  # own level must exceed the crosstalk expected from a transcribed other talker by this
MIN_ACTIVE = 0.050  # s: shorter activity blips are dropped


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class SpeakerInfo:
    letter: str
    channel: int  # headset channel: audio/<meeting>.Headset-<channel>.wav
    global_name: str  # corpus-wide speaker id, e.g. FEE005


@dataclass(frozen=True)
class Spurt:
    speaker: str
    start: float
    end: float
    words: tuple[str, ...]
    backchannel: bool


@dataclass
class Pause:
    meeting: str
    speaker: str  # NXT letter A-E
    onset: float  # s, end of the spurt before the pause
    resume: float | None  # s, start of the speaker's next spurt (None: never speaks again)
    label: int  # 1 shift, 0 hold
    pause_ms: float  # resume - onset for holds, NaN for shifts
    reason: str  # hold: "resume"; shift: "floor_taken", "timeout" (no resume within MAX_HOLD), "end"
    floor_taker: str = ""  # letter of whoever took the floor (reason floor_taken)
    gap_ms: float = math.nan  # resume - onset whatever the label (NaN if never resumes)
    next_other_ms: float = math.nan  # start of the next non-backchannel spurt of someone else, from onset
    overlap_at_onset: bool = False  # another speaker (non-backchannel) is talking at the onset
    backchannel_in_pause: bool = False  # someone backchannelled during the pause window
    own_backchannel: bool = False  # the spurt before the pause is itself a backchannel ("yeah")
    spurt_ms: float = math.nan  # duration of the spurt before the pause
    text: str = ""


# ---------------------------------------------------------------- annotations


def _norm(w: str) -> str:
    return re.sub(r"[^a-z\-']", "", w.lower())


def is_backchannel(words: list[str] | tuple[str, ...], dur: float) -> bool:
    toks = [t for t in (_norm(w) for w in words) if t]
    if not toks or dur >= BACKCHANNEL_MAX_DUR or len(toks) > BACKCHANNEL_MAX_WORDS:
        return False
    return all(t in BACKCHANNEL_WORDS for t in toks)


def read_words(path: Path | str) -> list[Word]:
    """Timed, non-punctuation words of one speaker, sorted by start time."""
    out = []
    for el in ET.parse(path).getroot().iter("w"):
        if el.get("punc") == "true":
            continue
        s, e, txt = el.get("starttime"), el.get("endtime"), (el.text or "").strip()
        if s is None or e is None or not txt:
            continue
        out.append(Word(float(s), float(e), txt))
    out.sort(key=lambda w: (w.start, w.end))
    return out


def read_speakers(meetings_xml: Path | str, meeting: str) -> dict[str, SpeakerInfo]:
    for m in ET.parse(meetings_xml).getroot().iter("meeting"):
        if m.get("observation") == meeting:
            return {
                sp.get("nxt_agent"): SpeakerInfo(sp.get("nxt_agent"), int(sp.get("channel")), sp.get("global_name") or "")
                for sp in m.iter("speaker")
            }
    raise KeyError(f"{meeting} not in {meetings_xml}")


def load_meeting_words(annotations_dir: Path | str, meeting: str) -> dict[str, list[Word]]:
    d = Path(annotations_dir) / "words"
    out = {p.name.split(".")[1]: read_words(p) for p in sorted(d.glob(f"{meeting}.*.words.xml"))}
    if not out:
        raise FileNotFoundError(f"no word files for {meeting} in {d}")
    return out


# ---------------------------------------------------------------- intervals


def merge_intervals(iv: list[tuple[float, float]], gap: float = 0.0) -> list[tuple[float, float]]:
    """Sort and merge intervals whose gap is < gap (touching/overlapping ones always merge)."""
    out: list[list[float]] = []
    for s, e in sorted(iv):
        if out and s - out[-1][1] < max(gap - 1e-6, 1e-9):  # tolerance: 0.7 - 0.5 < 0.2 in floats
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def word_intervals(words: list[Word]) -> list[tuple[float, float]]:
    return merge_intervals([(w.start, w.end) for w in words if w.end > w.start] or [(w.start, w.end) for w in words])


def _assign_words(words: list[Word], iv: list[tuple[float, float]]) -> list[list[Word]]:
    """Give each word to the interval it overlaps most (nearest interval if none)."""
    groups: list[list[Word]] = [[] for _ in iv]
    if not iv:
        return groups
    starts = [s for s, _ in iv]
    for w in words:
        k = bisect.bisect_right(starts, w.end)
        best, best_ov, best_dist = 0, -1.0, math.inf
        for j in range(max(0, k - 3), min(len(iv), k + 1)):
            s, e = iv[j]
            ov = min(w.end, e) - max(w.start, s)
            dist = 0.0 if ov > 0 else max(s - w.end, w.start - e)
            if ov > best_ov + 1e-9 or (best_ov <= 0 and ov <= 0 and dist < best_dist):
                best, best_ov, best_dist = j, ov, dist
        groups[best].append(w)
    return groups


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


# ---------------------------------------------------------------- pauses + labels


def make_spurts(words: list[Word], speech: list[tuple[float, float]] | None, speaker: str) -> list[Spurt]:
    iv = merge_intervals(speech if speech is not None else word_intervals(words), MIN_PAUSE)
    return [
        Spurt(speaker, s, e, tuple(w.text for w in g), is_backchannel([w.text for w in g], e - s) if g else e - s < BACKCHANNEL_MAX_DUR)
        for (s, e), g in zip(iv, _assign_words(words, iv))
    ]


def derive_pauses(
    words_by_speaker: dict[str, list[Word]],
    speech_by_speaker: dict[str, list[tuple[float, float]]] | None = None,
    meeting: str = "",
) -> list[Pause]:
    """All pauses of all speakers of a meeting, labelled shift/hold (see module docstring)."""
    speech_by_speaker = speech_by_speaker or {}
    all_spurts = {spk: make_spurts(ws, speech_by_speaker.get(spk), spk) for spk, ws in words_by_speaker.items()}
    pauses: list[Pause] = []
    for spk, own in all_spurts.items():
        others = sorted((s for o, ss in all_spurts.items() if o != spk for s in ss), key=lambda s: s.start)
        floor = [s for s in others if not s.backchannel]
        bcs = [s for s in others if s.backchannel]
        fstarts = [s.start for s in floor]
        turn_start = 0
        for k, sp in enumerate(own):
            onset = sp.end
            resume = own[k + 1].start if k + 1 < len(own) else None
            window_end = onset + MAX_HOLD if resume is None else min(resume, onset + MAX_HOLD)
            taker, taker_t, overlap_at_onset, next_other = "", math.inf, False, math.inf
            for s in floor[bisect.bisect_left(fstarts, onset - 120.0) :]:
                if s.start >= window_end and s.start >= next_other:
                    break
                if s.end > onset + FLOOR_MIN_OVERLAP:
                    next_other = min(next_other, s.start)
                if s.start < onset < s.end:
                    overlap_at_onset = True
                if _overlap(onset, window_end, s.start, s.end) >= FLOOR_MIN_OVERLAP:
                    t = max(onset, s.start) + FLOOR_MIN_OVERLAP  # when the floor counts as taken
                    if t < taker_t:
                        taker, taker_t = s.speaker, t
            bc = any(_overlap(onset, window_end, s.start, s.end) > 0 for s in bcs if s.start < window_end)
            if taker:
                label, reason = 1, "floor_taken"
            elif resume is None:
                label, reason = 1, "end"
            elif resume - onset <= MAX_HOLD:
                label, reason = 0, "resume"
            else:
                label, reason = 1, "timeout"
            words = [w for x in own[turn_start : k + 1] for w in x.words][-MAX_TEXT_WORDS:]
            pauses.append(
                Pause(
                    meeting=meeting,
                    speaker=spk,
                    onset=onset,
                    resume=resume,
                    label=label,
                    pause_ms=(resume - onset) * 1000.0 if label == 0 else math.nan,
                    reason=reason,
                    floor_taker=taker,
                    gap_ms=(resume - onset) * 1000.0 if resume is not None else math.nan,
                    next_other_ms=(next_other - onset) * 1000.0 if math.isfinite(next_other) else math.nan,
                    overlap_at_onset=overlap_at_onset,
                    backchannel_in_pause=bc,
                    own_backchannel=sp.backchannel,
                    spurt_ms=(sp.end - sp.start) * 1000.0,
                    text=" ".join(words),
                )
            )
            if label == 1:
                turn_start = k + 1
    pauses.sort(key=lambda p: (p.onset, p.speaker))
    return pauses


# ---------------------------------------------------------------- headset voice activity


def frame_db(path: Path | str, hop: float = HOP, win: float = WIN) -> np.ndarray:
    """Frame energy in dB (frame i covers [i*hop, i*hop + win)) of a 16 kHz mono file."""
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    h, w = int(round(hop * sr)), int(round(win * sr))
    cs = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    del x
    n = max(0, (len(cs) - 1 - w) // h + 1)
    idx = np.arange(n) * h
    p = (cs[idx + w] - cs[idx]) / w
    return (10 * np.log10(p + 1e-10)).astype(np.float32)


def _mask_from_intervals(iv: list[tuple[float, float]], n: int, hop: float, pad: float = 0.0) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for s, e in iv:
        a, b = max(0, int(math.floor((s - pad) / hop))), min(n, int(math.ceil((e + pad) / hop)))
        if b > a:
            m[a:b] = True
    return m


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def headset_activity(
    db_by_speaker: dict[str, np.ndarray],
    words_by_speaker: dict[str, list[Word]],
    hop: float = HOP,
    win: float = WIN,
) -> tuple[dict[str, list[tuple[float, float]]], dict[str, dict[str, float]]]:
    """Speech intervals per speaker from headset energies, within the speaker's (padded) word spans.

    A frame is active for speaker A if
    (1) it is inside A's word spans padded by WORD_PAD;
    (2) A's headset level is above noise + REL_THRESHOLD * (speech - noise), noise = 5th percentile of A's
        levels, speech = median level where only A is transcribed;
    (3) crosstalk check: for every other speaker B transcribed at that moment, A's level is at least
        XTALK_MARGIN_DB above the crosstalk expected from B, i.e. B's own headset level + coupling(A<-B), where
        coupling(A<-B) = median of (level_A - level_B) over frames where only B is transcribed and B is above
        threshold. Coupling is estimated per meeting and pair, so gain differences between headsets cancel.
    Returns intervals and the per-speaker levels (plus couplings) used.
    """
    n = min(len(v) for v in db_by_speaker.values())
    spk = [s for s in words_by_speaker if s in db_by_speaker]
    db = {s: db_by_speaker[s][:n].astype(np.float32) for s in spk}
    region = {s: _mask_from_intervals(word_intervals(words_by_speaker[s]), n, hop, WORD_PAD) for s in spk}
    tight = {s: _mask_from_intervals(word_intervals(words_by_speaker[s]), n, hop) for s in spk}
    stats: dict[str, dict[str, float]] = {}
    solo = {}
    for s in spk:
        solo[s] = tight[s].copy()
        for o in spk:
            if o != s:
                solo[s] &= ~region[o]
        ref = db[s][solo[s]] if solo[s].sum() > 500 else db[s][tight[s]] if tight[s].any() else db[s]
        noise, speech = float(np.percentile(db[s], 5)), float(np.median(ref))
        stats[s] = {"noise_db": noise, "speech_db": speech, "threshold_db": noise + REL_THRESHOLD * (speech - noise)}
    out = {}
    min_run = int(round(MIN_ACTIVE / hop))
    for s in spk:
        act = region[s] & (db[s] > stats[s]["threshold_db"])
        for o in spk:
            if o == s:
                continue
            ref = solo[o] & (db[o] > stats[o]["threshold_db"])
            coupling = float(np.median(db[s][ref] - db[o][ref])) if ref.sum() > 100 else -20.0
            stats[s][f"coupling_from_{o}"] = coupling
            act &= ~region[o] | (db[s] >= db[o] + coupling + XTALK_MARGIN_DB)
        c = win / 2  # frame i is centred at i * hop + win / 2
        out[s] = [(a * hop + c - hop / 2, (b - 1) * hop + c + hop / 2) for a, b in _runs(act) if b - a >= min_run]
    return out, stats
