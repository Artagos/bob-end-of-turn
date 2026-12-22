"""Speech-to-text exactly as Bob runs it (faster-whisper), cached per source, plus WER helpers.

Bob's brain (`config.yaml` `stt.backends.local`, `stackchan_agent.providers.local_speech.FasterWhisperSTT`):
model `small`, device `cpu`, compute_type `int8`, language `en`, beam_size 1 (the class default; config
doesn't override it), vad_filter off (the listener's VAD already cut the utterance), without_timestamps,
condition_on_previous_text off, no initial prompt. `hotwords` are the names Bob knows (people + its own
name): none here, AMI speakers are strangers. cpu_threads: 8 in Bob; we have 6 cores.

Approximation: at a pause Bob transcribes the utterance so far (from where his VAD started it). We
transcribe the example clip, i.e. the last <= 8 s up to the decision point (pause onset + 200 ms), so for
long turns the text only covers the last 8 s.

    from turntaking.asr import Transcriber
    tr = Transcriber()                    # loads the model on first use
    tr.transcribe(wav)                    # {"asr_text", "avg_logprob", "no_speech_prob", "seconds"}

Cache: data/asr/<source>.parquet with columns ASR_COLUMNS (one row per manifest id).
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from turntaking.manifest import ROOT

ASR_COLUMNS = ["id", "asr_text", "avg_logprob", "no_speech_prob", "seconds", "n_tokens"]
WHISPER_DIR = Path.home() / ".cache" / "stackchan-agent" / "whisper"  # Bob's download_root (shared)


@dataclass(frozen=True)
class AsrConfig:
    """Bob's faster-whisper options (see the module docstring)."""

    model: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = "en"
    beam_size: int = 1
    vad_filter: bool = False
    without_timestamps: bool = True
    condition_on_previous_text: bool = False
    hotwords: str | None = None
    initial_prompt: str | None = None
    cpu_threads: int = 6
    download_root: str = field(default_factory=lambda: str(WHISPER_DIR))

    def transcribe_kwargs(self) -> dict:
        return {"language": self.language, "beam_size": self.beam_size, "hotwords": self.hotwords,
                "vad_filter": self.vad_filter, "without_timestamps": self.without_timestamps,
                "condition_on_previous_text": self.condition_on_previous_text,
                "initial_prompt": self.initial_prompt}


def summarize_segments(segments: Iterable) -> dict:
    """Join segment texts like Bob does; token-weighted mean avg_logprob, mean no_speech_prob."""
    texts, lps, nsp, ntok = [], [], [], []
    for s in segments:
        texts.append(s.text.strip())
        n = max(1, len(getattr(s, "tokens", None) or []))
        lps.append(s.avg_logprob)
        nsp.append(s.no_speech_prob)
        ntok.append(n)
    if not texts:
        return {"asr_text": "", "avg_logprob": math.nan, "no_speech_prob": math.nan, "n_tokens": 0}
    w = np.asarray(ntok, dtype=float)
    return {"asr_text": " ".join(texts).strip(),
            "avg_logprob": float(np.average(lps, weights=w)),
            "no_speech_prob": float(np.mean(nsp)),
            "n_tokens": int(w.sum())}


class Transcriber:
    """faster-whisper with Bob's options; the model is loaded lazily (tests inject a fake `model`)."""

    def __init__(self, config: AsrConfig | None = None, model=None) -> None:
        self.config = config or AsrConfig()
        self._model = model

    @property
    def model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            c = self.config
            self._model = WhisperModel(c.model, device=c.device, compute_type=c.compute_type,
                                       cpu_threads=c.cpu_threads, download_root=c.download_root)
        return self._model

    def transcribe(self, wav: np.ndarray) -> dict:
        """wav: float32 mono 16 kHz in [-1, 1]. `seconds` = wall time incl. consuming the generator."""
        model = self.model
        t0 = time.perf_counter()
        segments, _ = model.transcribe(np.asarray(wav, dtype=np.float32), **self.config.transcribe_kwargs())
        out = summarize_segments(segments)  # the generator does the decoding: time it too
        out["seconds"] = time.perf_counter() - t0
        return out


# ---------------------------------------------------------------- text normalisation + WER

_NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
        "7": "seven", "8": "eight", "9": "nine", "10": "ten"}
# AMI spellings of fillers / Whisper spellings: map both to one form so WER doesn't count them.
_SPELLING = {"mm-hmm": "mmhmm", "mhm": "mmhmm", "mm-hm": "mmhmm", "uh-huh": "uhhuh", "hmm": "hmm", "hm": "hmm",
             "um": "um", "umm": "um", "uhm": "um", "erm": "um", "uh": "uh", "er": "uh", "ok": "okay",
             "o.k.": "okay"}


FILLER_FORMS = {"um", "uh", "mmhmm", "hmm", "uhhuh", "mm", "ah", "oh"}


def normalize(text: str, drop_fillers: bool = False) -> str:
    """Lower case, no punctuation (apostrophes kept inside words), digits 0-10 spelled, fillers unified
    (and dropped with drop_fillers: Whisper leaves most disfluencies out by design)."""
    t = re.sub(r"[^a-z0-9'\- ]+", " ", (text or "").lower())
    words = []
    for w in t.split():
        w = w.strip("'-")
        if w in _SPELLING:
            words.append(_SPELLING[w])
            continue
        for part in w.split("-"):
            part = part.strip("'")
            if part:
                words.append(_SPELLING.get(part, _NUM.get(part, part)))
    if drop_fillers:
        words = [w for w in words if w not in FILLER_FORMS]
    return " ".join(words)


def strip_punct(text: str) -> str:
    """Whisper text without punctuation, original case kept (the 'no punctuation' text variant)."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w' ]+", " ", text or "")).strip()


def wer(refs: list[str], hyps: list[str], drop_fillers: bool = False) -> dict:
    """Corpus WER (normalised) with its parts. Pairs with an empty reference count only as insertions."""
    import jiwer

    r = [normalize(x, drop_fillers) for x in refs]
    h = [normalize(x, drop_fillers) for x in hyps]
    keep = [i for i, x in enumerate(r) if x]
    n_ref = sum(len(r[i].split()) for i in keep)
    extra_ins = sum(len(h[i].split()) for i in range(len(r)) if not r[i])
    if not keep:
        return {"wer": math.nan, "sub": 0, "del": 0, "ins": extra_ins, "ref_words": 0, "n": 0}
    o = jiwer.process_words([r[i] for i in keep], [h[i] if h[i] else "" for i in keep])
    ins = o.insertions + extra_ins
    return {"wer": (o.substitutions + o.deletions + ins) / n_ref, "sub": o.substitutions,
            "del": o.deletions, "ins": ins, "ref_words": n_ref, "n": len(r)}


def window_reference(words: list, start: float, end: float) -> str:
    """The speaker's manual words inside the clip window [start, end] (word midpoint inside)."""
    return " ".join(w.text for w in words if start <= (w.start + w.end) / 2 <= end)


# ---------------------------------------------------------------- cache

def asr_path(source: str, root: Path | str | None = None) -> Path:
    return Path(root or ROOT) / "data" / "asr" / f"{source}.parquet"


def load_cache(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=ASR_COLUMNS)
    return pd.read_parquet(path)


def save_cache(df: pd.DataFrame, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    df[ASR_COLUMNS].drop_duplicates("id", keep="last").to_parquet(tmp, index=False)
    tmp.replace(path)


def todo_ids(man: pd.DataFrame, cache: pd.DataFrame) -> pd.DataFrame:
    return man[~man["id"].isin(set(cache["id"]))]


def run_cache(jobs: list[tuple[str, str]], path: Path | str, transcribe_many: Callable[[list[tuple[str, str]]], list[dict]],
              chunk: int = 200, log: Callable[[str], None] = print) -> pd.DataFrame:
    """Transcribe (id, audio_path) jobs not yet in the cache, checkpointing every `chunk` clips.

    transcribe_many(list of (id, path)) -> list of dicts with ASR_COLUMNS (it may fan out to workers)."""
    cache = load_cache(path)
    done = set(cache["id"])
    jobs = [j for j in jobs if j[0] not in done]
    t0 = time.time()
    for k in range(0, len(jobs), chunk):
        rows = transcribe_many(jobs[k:k + chunk])
        new = pd.DataFrame(rows, columns=ASR_COLUMNS)
        cache = new if cache.empty else pd.concat([cache, new], ignore_index=True)
        save_cache(cache, path)
        n = min(k + chunk, len(jobs))
        el = time.time() - t0
        log(f"  {n}/{len(jobs)} clips, {el:.0f} s, ETA {el / n * (len(jobs) - n) / 60:.0f} min")
    return cache


def config_dict(c: AsrConfig) -> dict:
    return asdict(c)
