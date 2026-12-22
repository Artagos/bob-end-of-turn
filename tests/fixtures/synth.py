"""A tiny synthetic manifest for tests: "speech" made of harmonic syllables.

Shifts end with a falling pitch, a long final syllable and fading energy; holds end with a rising pitch and
a short, abrupt final syllable. Every clip ends with `decision_ms` of silence, like the real clips.

    python -m tests.fixtures.synth /tmp/synth 60      # writes /tmp/synth/data/manifests/synth.parquet
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

SR = 16_000
HOLD_ENDINGS = ["and", "um", "so", "but", "uh"]
SHIFT_ENDINGS = ["today", "please", "thanks", "what", "done"]


def synth_clip(label: int, f0: float, rng: np.random.Generator, decision_ms: float = 200,
               flip: float = 0.15) -> np.ndarray:
    """One clip; with probability `flip` it gets the other class's ending (so the task isn't trivial)."""
    ending = 1 - label if rng.random() < flip else label
    parts = []
    n_syll = int(rng.integers(4, 12))
    for i in range(n_syll):
        last = i == n_syll - 1
        dur = rng.uniform(0.12, 0.22)
        start_st, end_st = rng.normal(0, 1.0), rng.normal(0, 1.0)
        amp_end = 1.0
        if last and ending == 1:  # turn end: lengthened, falling, fading
            dur *= 1.8
            start_st, end_st, amp_end = 0.0, -5.0, 0.15
        elif last:  # hold: short, rising, abrupt
            dur *= 0.8
            start_st, end_st = 0.0, 3.0
        n = int(dur * SR)
        st = np.linspace(start_st, end_st, n)
        freq = f0 * 2 ** (st / 12)
        phase = 2 * np.pi * np.cumsum(freq) / SR
        tone = sum(np.sin(k * phase) / k for k in range(1, 6))
        env = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (0.02 * SR)) * np.linspace(1, amp_end, n)
        parts.append(0.3 * tone * env)
        if not last:
            parts.append(np.zeros(int(rng.uniform(0.03, 0.09) * SR)))
    parts.append(np.zeros(int(decision_ms / 1000 * SR)))
    wav = np.concatenate(parts)
    wav += rng.normal(0, 0.002, len(wav))
    return wav.astype(np.float32)


def make_synth_manifest(root: Path | str, n: int = 60, seed: int = 0, source: str = "synth") -> Path:
    """Write clips under root/data/clips/<source>/ and the manifest; return the manifest path."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    clip_dir = root / "data" / "clips" / source
    clip_dir.mkdir(parents=True, exist_ok=True)
    n_speakers = 6
    speaker_f0 = rng.uniform(100, 230, n_speakers)
    split_of = {0: "train", 1: "train", 2: "train", 3: "train", 4: "val", 5: "test"}
    rows = []
    for i in range(n):
        spk = i % n_speakers
        label = int(rng.random() < 0.5)
        wav = synth_clip(label, speaker_f0[spk], rng)
        rel = f"data/clips/{source}/{i:05d}.wav"
        sf.write(root / rel, wav, SR, subtype="PCM_16")
        words = ["i", "want", "to", "go", "to", "the", "shop"][: int(rng.integers(2, 7))]
        words.append(rng.choice(SHIFT_ENDINGS if label else HOLD_ENDINGS))
        rows.append({
            "id": f"{source}:{i:05d}",
            "source": source,
            "split": split_of[spk],
            "audio_path": rel,
            "label": label,
            "pause_ms": np.nan if label else float(rng.uniform(250, 2500)),
            "decision_ms": 200.0,
            "speaker": f"spk{spk}",
            "session": f"sess{spk}",
            "language": "en",
            "text": " ".join(words) if i % 2 == 0 else "",
        })
    path = root / "data" / "manifests" / f"{source}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


if __name__ == "__main__":
    print(make_synth_manifest(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60))
