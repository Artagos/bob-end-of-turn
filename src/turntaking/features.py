"""Interpretable features from the audio before the decision point (+ a few text features).

Everything is measured relative to the end of speech in the clip ("the end"), and pitch/energy are
normalised by the same clip (the speaker's turn so far), so a deep voice and a high voice look alike.

    uv run python -m turntaking.features --manifest data/manifests/ami_array.parquet --workers 4
    # -> data/features/ami_array.parquet (one row per id; re-running only computes new ids)
    uv run python -m turntaking.features --manifest data/manifests/smartturn.parquet --trim-silence-ms 200
    # -> data/features/smartturn_trim200.parquet (trailing silence cut to 200 ms first)
"""

from __future__ import annotations

import argparse
import os
import re
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth
from scipy.signal import find_peaks
from tqdm import tqdm

from turntaking.manifest import ROOT, SR, load_audio, load_manifest, resolve

HOP_S = 0.01  # 10 ms frames
END_WIN_S = 0.5  # "the end" = the last 500 ms of speech
LAST_WIN_S = 0.3

FILLERS = {"um", "uh", "er", "erm", "uhm", "hmm", "mm", "mhm", "ah", "eh"}
CONJUNCTIONS = {"and", "but", "so", "or", "because", "cause", "then", "if", "that", "which", "like"}
FUNCTION_WORDS = {"the", "a", "an", "to", "of", "with", "for", "in", "on", "at", "my", "your", "i", "is", "was"}
QUESTION_WORDS = {"what", "where", "when", "who", "whom", "why", "how", "which", "whose"}
QUESTION_STARTS = QUESTION_WORDS | {"is", "are", "do", "does", "did", "can", "could", "will", "would", "should"}

AUDIO_FEATURES = [
    "speech_dur_s", "speech_ratio", "n_internal_pauses", "trail_sil_ms",
    "f0_median_hz", "f0_range_st", "f0_final_st", "f0_final_slope", "f0_last_st",
    "voiced_frac_end", "unvoiced_tail_ms",
    "energy_final_rel", "energy_slope_end",
    "last_seg_ms", "last_seg_rel",
    "syll_rate", "syll_rate_end_ratio",
]
# Depend on where the clip was cut, not on the speaker: kept for data checks, not used by the models.
CLIP_EDGE_FEATURES = ["trail_sil_ms"]
MODEL_AUDIO_FEATURES = [f for f in AUDIO_FEATURES if f not in CLIP_EDGE_FEATURES]
TEXT_FEATURES = ["has_text", "n_words", "last_is_filler", "last_is_conj", "last_is_function",
                 "last_is_qword", "first_is_qstart", "ends_qmark"]
# has_text is 1 for 99.4% of AMI pauses (manual transcript) and 99.7% (Bob's ASR on the table mic): no
# information, so no model uses it (kept in the feature files for data checks).
MODEL_TEXT_FEATURES = [f for f in TEXT_FEATURES if f != "has_text"]
COLUMNS = ["id"] + AUDIO_FEATURES + TEXT_FEATURES


def _slope(t: np.ndarray, y: np.ndarray) -> float:
    return float(np.polyfit(t, y, 1)[0]) if len(t) >= 3 and np.ptp(t) > 0 else np.nan


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of consecutive True values."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def energy_db(wav: np.ndarray) -> np.ndarray:
    """Frame energy in dB (25 ms window, 10 ms hop)."""
    hop, win = int(HOP_S * SR), int(0.025 * SR)
    n = max(1, 1 + (len(wav) - win) // hop)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    frames = np.pad(wav, (0, max(0, idx.max() + 1 - len(wav))))[idx]
    return 10 * np.log10(np.mean(frames**2, axis=1) + 1e-10)


def speech_mask(db: np.ndarray) -> np.ndarray:
    """Crude energy VAD: frames well above the clip's noise floor."""
    lo, hi = np.percentile(db, 5), np.percentile(db, 95)
    thr = max(lo + 0.35 * (hi - lo), hi - 35)
    return db > thr


def audio_features(wav: np.ndarray) -> dict:
    f = dict.fromkeys(AUDIO_FEATURES, np.nan)
    db = energy_db(wav)
    t_db = np.arange(len(db)) * HOP_S + 0.0125
    speech = speech_mask(db)
    if speech.sum() < 5:
        return f
    first, last = np.flatnonzero(speech)[[0, -1]]
    end_t = t_db[last]  # end of speech
    clip_end = len(wav) / SR
    f["speech_dur_s"] = end_t - t_db[first]
    f["speech_ratio"] = speech[first:last + 1].mean()
    gaps = [b - a for a, b in _runs(~speech[first:last + 1])]
    f["n_internal_pauses"] = sum(g * HOP_S >= 0.15 for g in gaps)
    f["trail_sil_ms"] = 1000 * (clip_end - end_t)

    # Energy at the end, relative to this speaker's turn.
    sp_db = db[speech]
    end = speech & (t_db >= end_t - END_WIN_S)
    f["energy_final_rel"] = db[speech & (t_db >= end_t - 0.2)].mean() - np.median(sp_db)
    f["energy_slope_end"] = _slope(t_db[end], db[end])

    # Pitch (Praat autocorrelation), in semitones relative to the clip's median F0.
    pitch = parselmouth.Sound(wav.astype(np.float64), SR).to_pitch(time_step=HOP_S, pitch_floor=75,
                                                                     pitch_ceiling=500)
    f0, t_f0 = pitch.selected_array["frequency"], pitch.xs()
    voiced = (f0 > 0) & (t_f0 <= end_t + 0.05)
    if voiced.sum() >= 5:
        med = np.median(f0[voiced])
        st = 12 * np.log2(np.where(voiced, f0, med) / med)
        f["f0_median_hz"] = med
        f["f0_range_st"] = np.percentile(st[voiced], 90) - np.percentile(st[voiced], 10)
        fin = voiced & (t_f0 >= end_t - LAST_WIN_S)
        f["f0_final_st"] = np.median(st[fin]) if fin.any() else np.nan
        end_v = voiced & (t_f0 >= end_t - END_WIN_S)
        f["f0_final_slope"] = _slope(t_f0[end_v], st[end_v])
        last_v = np.flatnonzero(voiced)[-1]
        f["f0_last_st"] = np.median(st[max(0, last_v - 4):last_v + 1][voiced[max(0, last_v - 4):last_v + 1]])
        f["unvoiced_tail_ms"] = max(0.0, 1000 * (end_t - t_f0[last_v]))
        win = (t_f0 >= end_t - LAST_WIN_S) & (t_f0 <= end_t)
        f["voiced_frac_end"] = voiced[win].mean() if win.any() else np.nan
        # Final-syllable lengthening proxy: last voiced stretch vs the typical one.
        segs = [(b - a) * HOP_S * 1000 for a, b in _runs(voiced) if b - a >= 3]
        if segs:
            f["last_seg_ms"] = segs[-1]
            f["last_seg_rel"] = segs[-1] / np.median(segs)
    else:
        f["voiced_frac_end"] = 0.0

    # Speech-rate proxy: energy peaks (≈ syllable nuclei) per second of speech, overall and at the end.
    smooth = np.convolve(db, np.ones(5) / 5, mode="same")
    peaks, _ = find_peaks(np.where(speech, smooth, smooth.min()), prominence=3, distance=8)
    sp_s = speech.sum() * HOP_S
    f["syll_rate"] = len(peaks) / sp_s
    end1 = speech & (t_db >= end_t - 1.0)
    if end1.sum() * HOP_S >= 0.3 and f["syll_rate"] > 0:
        f["syll_rate_end_ratio"] = (np.isin(np.flatnonzero(end1), peaks).sum() / (end1.sum() * HOP_S)) / f["syll_rate"]
    return {k: float(v) for k, v in f.items()}


def text_features(text: str) -> dict:
    words = re.findall(r"[a-z']+", (text or "").lower())
    if not words:
        return {"has_text": 0.0} | dict.fromkeys(TEXT_FEATURES[1:], np.nan)
    last = words[-1]
    return {
        "has_text": 1.0,
        "n_words": float(len(words)),
        "last_is_filler": float(last in FILLERS),
        "last_is_conj": float(last in CONJUNCTIONS),
        "last_is_function": float(last in FUNCTION_WORDS),
        "last_is_qword": float(last in QUESTION_WORDS),
        "first_is_qstart": float(words[0] in QUESTION_STARTS),
        "ends_qmark": float(text.rstrip().endswith("?")),
    }


def trim_silence(wav: np.ndarray, decision_ms: float, keep_ms: float) -> np.ndarray:
    """Cut the observed silence at the end of the clip (decision_ms) down to keep_ms.

    Smart Turn clips carry different amounts of trailing silence per class (a shortcut Bob never has:
    he always decides after the same 200 ms). Clips with less silence than keep_ms are left alone."""
    cut = int(max(0.0, decision_ms - keep_ms) / 1000 * SR)
    return wav[: len(wav) - cut] if 0 < cut < len(wav) else wav


def _one(args: tuple) -> dict:
    id_, path, text, decision_ms, trim_ms = args
    try:
        wav = load_audio(path)
        if trim_ms is not None:
            wav = trim_silence(wav, decision_ms, trim_ms)
        feats = audio_features(wav)
    except Exception as e:  # a broken clip must not kill a 10k-clip run
        print(f"feature error {id_}: {e}")
        feats = dict.fromkeys(AUDIO_FEATURES, np.nan)
    return {"id": id_} | feats | text_features(text)


def compute(man: pd.DataFrame, workers: int = 4, root: Path | str | None = None,
            trim_ms: float | None = None) -> pd.DataFrame:
    jobs = [(r.id, str(resolve(r.audio_path, root)), r.text, r.decision_ms, trim_ms) for r in man.itertuples()]
    if workers <= 1:
        rows = [_one(j) for j in tqdm(jobs, desc="features")]
    else:
        with mp.get_context("forkserver").Pool(workers) as pool:
            rows = list(tqdm(pool.imap(_one, jobs, chunksize=16), total=len(jobs), desc="features"))
    return pd.DataFrame(rows, columns=COLUMNS)


def build(man: pd.DataFrame, out: Path | str, workers: int = 4, root: Path | str | None = None,
          chunk: int = 5000, trim_ms: float | None = None) -> pd.DataFrame:
    """Features for every id in the manifest, cached in `out` (only missing ids are computed).

    trim_ms: first cut each clip's trailing silence to this (see trim_silence); use its own cache file."""
    out = Path(out)
    have = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["id"])
    if not have.empty and list(have.columns) != COLUMNS:  # feature list changed: recompute
        print(f"{out}: cached columns differ from the current feature list, recomputing")
        have = pd.DataFrame(columns=["id"])
    todo = man[~man["id"].isin(have["id"])]
    for start in range(0, len(todo), chunk):  # checkpoint every `chunk` clips
        new = compute(todo.iloc[start:start + chunk], workers, root, trim_ms)
        have = new if have.empty else pd.concat([have, new], ignore_index=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        have.to_parquet(out, index=False)
    return man[["id"]].merge(have, on="id", how="left")


def feature_path(source: str, root: Path | str | None = None, trim_ms: float | None = None) -> Path:
    suffix = "" if trim_ms is None else f"_trim{int(trim_ms)}"
    return Path(root or ROOT) / "data" / "features" / f"{source}{suffix}.parquet"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--out", help="default data/features/<source>[_trim<ms>].parquet")
    ap.add_argument("--trim-silence-ms", type=float, help="cut trailing silence to this first (Smart Turn: 200)")
    args = ap.parse_args(argv)
    man = load_manifest(args.manifest)
    out = args.out or feature_path(Path(args.manifest).stem, trim_ms=args.trim_silence_ms)
    feats = build(man, out, args.workers, trim_ms=args.trim_silence_ms)
    print(f"{len(feats)} rows -> {out}")
    print(feats[AUDIO_FEATURES + TEXT_FEATURES].describe().T[["mean", "std", "min", "max"]].round(3))


if __name__ == "__main__":
    main()
