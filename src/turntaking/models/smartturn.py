"""Pretrained Pipecat Smart Turn v3 (ONNX), zero-shot.

Weights: https://huggingface.co/pipecat-ai/smart-turn-v3 (BSD 2-clause), revision f766f81d.
  smart-turn-v3.2-cpu.onnx  int8, 8.7 MB  (default; what Pipecat runs on CPU)
  smart-turn-v3.2-gpu.onnx  fp32, 32 MB
Whisper-Tiny encoder + linear head, input (B, 80, 800) log-mel, output (B, 1) = P(complete) (the ONNX
output is named "logits" but already has the sigmoid applied).

Preprocessing copied from github.com/pipecat-ai/smart-turn @ 4e12f2bb:
  - audio_utils.py  truncate_audio_to_last_n_seconds: keep the LAST 8 s; if shorter, zero-pad at the
    BEGINNING so the speech sits at the end of the window.
  - inference.py    WhisperFeatureExtractor(chunk_length=8)(audio, sampling_rate=16000, return_tensors="np",
                    padding="max_length", max_length=8*16000, truncation=True, do_normalize=True)
                    (do_normalize = zero-mean/unit-variance over the whole padded 8 s window)
  - inference.py    build_session: ORT_SEQUENTIAL, inter_op_num_threads=1, ORT_ENABLE_ALL
  - inference.py / benchmark.py: prediction = probability > 0.5
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from turntaking.manifest import ROOT

SR = 16_000
SECONDS = 8
MODEL_DIR = ROOT / "data/raw/smartturn/model"
VARIANTS = {"cpu": "smart-turn-v3.2-cpu.onnx", "gpu": "smart-turn-v3.2-gpu.onnx"}
HF_REPO = "pipecat-ai/smart-turn-v3"
HF_REVISION = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"


def truncate_audio_to_last_n_seconds(audio_array: np.ndarray, n_seconds: int = SECONDS,
                                     sample_rate: int = SR) -> np.ndarray:
    """Verbatim logic of smart-turn/audio_utils.py."""
    max_samples = n_seconds * sample_rate
    if len(audio_array) > max_samples:
        return audio_array[-max_samples:]
    elif len(audio_array) < max_samples:
        padding = max_samples - len(audio_array)
        return np.pad(audio_array, (padding, 0), mode="constant", constant_values=0)
    return audio_array


def model_path(variant: str = "cpu", download: bool = True) -> Path:
    path = MODEL_DIR / VARIANTS[variant]
    if not path.exists() and download:
        from huggingface_hub import hf_hub_download

        hf_hub_download(HF_REPO, VARIANTS[variant], revision=HF_REVISION, local_dir=str(MODEL_DIR))
    return path


class SmartTurnV3:
    def __init__(self, onnx_path: Path | str | None = None, variant: str = "cpu", intra_threads: int = 0):
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor

        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = intra_threads  # 0 = onnxruntime default (all visible cores)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.path = Path(onnx_path) if onnx_path else model_path(variant)
        self.session = ort.InferenceSession(str(self.path), sess_options=so, providers=["CPUExecutionProvider"])
        self.feature_extractor = WhisperFeatureExtractor(chunk_length=SECONDS)

    def features(self, audio: np.ndarray) -> np.ndarray:
        """16 kHz float32 mono -> (1, 80, 800) float32, exactly as smart-turn/inference.py."""
        audio = truncate_audio_to_last_n_seconds(np.asarray(audio, dtype=np.float32), n_seconds=SECONDS)
        inputs = self.feature_extractor(
            audio,
            sampling_rate=SR,
            return_tensors="np",
            padding="max_length",
            max_length=SECONDS * SR,
            truncation=True,
            do_normalize=True,
        )
        return np.expand_dims(inputs.input_features.squeeze(0).astype(np.float32), axis=0)

    def run(self, feats: np.ndarray) -> np.ndarray:
        """(B, 80, 800) -> (B,) P(complete)."""
        return self.session.run(None, {"input_features": feats})[0].reshape(-1)

    def predict_proba(self, audio: np.ndarray) -> float:
        return float(self.run(self.features(audio))[0])

    def predict_batch(self, audios: list[np.ndarray]) -> np.ndarray:
        return self.run(np.concatenate([self.features(a) for a in audios], axis=0))
