"""Pipecat Smart Turn v3.2 datasets -> README manifest (source `smartturn`).

Upstream (CC BY 4.0):
  https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test   (31,527 clips, 23 languages)
  https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train  (270,946 clips, ~41 GB)

Parquet columns: audio {bytes: FLAC 16 kHz mono 16-bit, path}, id (uuid), language (ISO 639-3),
endpoint_bool (True = complete), midfiller, endfiller, synthetic, spoken_text (always null), dataset
(sub-corpus: chirp3_1, liva_1, ...). There is no speaker or session field.

Conversion, one row per clip:
- label = 1 if endpoint_bool (complete = shift) else 0 (incomplete = hold)
- audio truncated to the last 8 s (what the model sees; see audio_utils.truncate_audio_to_last_n_seconds
  in github.com/pipecat-ai/smart-turn), written as 16-bit WAV, never padded
- pause_ms = NaN (unknown: clips are isolated utterances)
- decision_ms = trailing silence measured in the clip with Silero VAD v6, the VAD Bob runs
  (trailing_silence_ms: trailing 32 ms frames with speech prob < 0.5, as Bob's listener counts silence).
  An energy-based measure is kept for reference (trailing_silence_energy_ms); it fails on the many
  clips that have background noise mixed in.
- split: upstream test -> "test"; upstream train -> "train"/"val" by a hash of the clip id
  (no speaker/session field exists, so this split is by example; see reports/smartturn.md).
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import soundfile as sf

SOURCE = "smartturn"
SR = 16_000
MAX_SECONDS = 8
TEST_REPO = "pipecat-ai/smart-turn-data-v3.2-test"
TRAIN_REPO = "pipecat-ai/smart-turn-data-v3.2-train"
TEST_REVISION = "dfc179241fee65b0efe81ca37786f41ce26f38ec"
TRAIN_REVISION = "f8c95d284595defb6b88a715c356cbc5c31b7ad1"
TRAIN_SHARDS = 83

META_COLUMNS = ["id", "language", "endpoint_bool", "midfiller", "endfiller", "synthetic", "dataset"]

# ISO 639-3 (upstream) -> ISO 639-1 (manifest). The original code is kept in `language_iso3`.
ISO3_TO_1 = {
    "ara": "ar", "ben": "bn", "dan": "da", "deu": "de", "eng": "en", "fin": "fi", "fra": "fr",
    "hin": "hi", "ind": "id", "ita": "it", "jpn": "ja", "kor": "ko", "mar": "mr", "nld": "nl",
    "nor": "no", "pol": "pl", "por": "pt", "rus": "ru", "spa": "es", "tur": "tr", "ukr": "uk",
    "vie": "vi", "zho": "zh",
}


# ---------------------------------------------------------------- audio helpers

def decode_audio(data: bytes) -> np.ndarray:
    """FLAC/WAV bytes -> float32 mono at 16 kHz (the datasets are already 16 kHz mono)."""
    wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SR:
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return wav.astype(np.float32)


def truncate_last(wav: np.ndarray, seconds: float = MAX_SECONDS, sr: int = SR) -> np.ndarray:
    """Keep the last `seconds` (Smart Turn keeps the end of the turn). Never pads."""
    n = int(seconds * sr)
    return wav[-n:] if len(wav) > n else wav


def trailing_silence_energy_ms(wav: np.ndarray, sr: int = SR, top_db: float = 40.0,
                        frame_ms: float = 25.0, hop_ms: float = 10.0) -> float:
    """Silence at the end of the clip, in ms.

    A frame is speech if its RMS is within `top_db` of the loudest frame (librosa.effects.trim style);
    trailing silence = clip end - end of the last speech frame. Background noise louder than
    peak - top_db counts as "speech", so on noisy clips this is a lower bound."""
    frame, hop = int(sr * frame_ms / 1000), int(sr * hop_ms / 1000)
    if len(wav) < frame:
        return 0.0
    n = 1 + (len(wav) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(wav[idx].astype(np.float64) ** 2, axis=1))
    peak = rms.max()
    if peak <= 0:
        return 1000.0 * len(wav) / sr
    active = np.flatnonzero(rms >= peak * 10 ** (-top_db / 20))
    end = active[-1] * hop + frame
    return 1000.0 * max(0, len(wav) - end) / sr


VAD_PATH = Path(__file__).resolve().parents[2] / "data/raw/smartturn/vad/silero_vad_v6.onnx"
# Same file as faster-whisper 1.2.1 faster_whisper/assets/silero_vad_v6.onnx (MIT), which Bob's listener uses.
VAD_URL = "https://raw.githubusercontent.com/SYSTRAN/faster-whisper/v1.2.1/faster_whisper/assets/silero_vad_v6.onnx"
VAD_SHA256 = "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2"
VAD_FRAME, VAD_CONTEXT = 512, 64


class SileroVAD:
    """Silero VAD v6, frame by frame with state, as stackchan_agent/listener.py StreamingVAD."""

    def __init__(self, path: Path | str = VAD_PATH):
        import onnxruntime

        path = Path(path)
        if not path.exists():
            import urllib.request

            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(VAD_URL, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != VAD_SHA256:
            raise RuntimeError(f"unexpected Silero VAD file: {path}")
        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self.session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"], sess_options=opts)

    def probs(self, wav: np.ndarray) -> np.ndarray:
        """Speech probability per 512-sample (32 ms) frame; a trailing partial frame is dropped."""
        h = np.zeros((1, 1, 128), np.float32)
        c = np.zeros((1, 1, 128), np.float32)
        context = np.zeros(VAD_CONTEXT, np.float32)
        n = len(wav) // VAD_FRAME
        out = np.empty(n, np.float32)
        for i in range(n):
            frame = wav[i * VAD_FRAME:(i + 1) * VAD_FRAME].astype(np.float32)
            x = np.concatenate([context, frame])[None, :]
            prob, h, c = self.session.run(None, {"input": x, "h": h, "c": c})
            context = frame[-VAD_CONTEXT:]
            out[i] = float(np.asarray(prob).reshape(-1)[0])
        return out


def trailing_silence_vad_ms(wav: np.ndarray, vad: SileroVAD, threshold: float = 0.5, sr: int = SR) -> float:
    """Silence at the end of the clip as Bob's listener sees it: trailing frames with P(speech) < threshold
    (plus the partial frame at the end). Whole clip silent -> its full length."""
    p = vad.probs(wav)
    speech = np.flatnonzero(p >= threshold)
    end = (speech[-1] + 1) * VAD_FRAME if len(speech) else 0
    return 1000.0 * (len(wav) - end) / sr


def write_wav(path: Path, wav: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(wav, -1.0, 1.0), sr, subtype="PCM_16", format="WAV")


# ---------------------------------------------------------------- splits / rows

def val_split_of(clip_id: str, val_frac: float = 0.1) -> str:
    """Deterministic train/val assignment from the clip uuid (by example: no speaker field upstream)."""
    h = int(hashlib.md5(clip_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < val_frac else "train"


def manifest_row(meta: dict, wav: np.ndarray, orig_len: int, split: str, hf_split: str,
                 audio_path: str, vad: SileroVAD | None = None) -> dict:
    """One README-schema row (+ extras) for a converted clip. `wav` is the truncated clip.

    decision_ms = Silero trailing silence if `vad` is given, else the energy measure."""
    iso3 = meta.get("language") or ""
    energy = trailing_silence_energy_ms(wav)
    silence = trailing_silence_vad_ms(wav, vad) if vad is not None else energy
    return {
        "id": f"{SOURCE}:{meta['id']}",
        "source": SOURCE,
        "split": split,
        "audio_path": audio_path,
        "label": int(bool(meta["endpoint_bool"])),
        "pause_ms": float("nan"),
        "decision_ms": float(silence),
        "speaker": "",
        "session": "",
        "language": ISO3_TO_1.get(iso3, iso3),
        "text": "",
        # extras
        "language_iso3": iso3,
        "dataset": meta.get("dataset") or "",
        "synthetic": meta.get("synthetic"),
        "midfiller": meta.get("midfiller"),
        "endfiller": meta.get("endfiller"),
        "hf_split": hf_split,
        "duration_s": len(wav) / SR,
        "orig_duration_s": orig_len / SR,
        "trailing_silence_ms": float(silence),
        "trailing_silence_energy_ms": float(energy),
        "silence_method": "silero_v6" if vad is not None else "energy",
    }


def iter_rows(parquet_path: Path | str, languages: set[str] | None = None,
              batch_size: int = 64) -> Iterator[dict]:
    """Stream rows of an upstream parquet shard (audio bytes + metadata), optionally filtered by language."""
    pf = pq.ParquetFile(str(parquet_path))
    for batch in pf.iter_batches(batch_size=batch_size, columns=["audio", *META_COLUMNS]):
        for row in batch.to_pylist():
            if languages is None or row["language"] in languages:
                yield row


def convert_rows(rows: Iterable[dict], hf_split: str, clips_root: Path, rel_root: Path,
                 val_frac: float = 0.1, overwrite: bool = False, vad: SileroVAD | None = None) -> list[dict]:
    """Decode, truncate to 8 s, write WAV, return manifest rows.

    Clips go to <clips_root>/<hf_split>/<uuid>.wav; audio_path is relative to `rel_root`."""
    out = []
    for row in rows:
        split = "test" if hf_split == "test" else val_split_of(row["id"], val_frac)
        wav_full = decode_audio(row["audio"]["bytes"])
        wav = truncate_last(wav_full)
        path = clips_root / hf_split / f"{row['id']}.wav"
        if overwrite or not path.exists():
            write_wav(path, wav)
        out.append(manifest_row(row, wav, len(wav_full), split, hf_split,
                                str(path.relative_to(rel_root)), vad=vad))
    return out


def filter_shard(src: Path | str, dst: Path | str, languages: set[str]) -> int:
    """Copy only rows in `languages` from an upstream parquet shard (audio bytes untouched)."""
    pf = pq.ParquetFile(str(src))
    writer = None
    n = 0
    try:
        value_set = pa.array(sorted(languages))
        for batch in pf.iter_batches(batch_size=200):
            mask = pc.is_in(batch.column("language"), value_set=value_set)
            sub = batch.filter(mask)
            if sub.num_rows == 0:
                continue
            if writer is None:
                writer = pq.ParquetWriter(str(dst), sub.schema)
            writer.write_batch(sub)
            n += sub.num_rows
    finally:
        if writer is not None:
            writer.close()
    return n


def finalize_manifest(rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df = df.sort_values(["split", "id"]).reset_index(drop=True)
    for col in ("synthetic", "midfiller", "endfiller"):
        df[col] = df[col].astype("boolean")
    return df
