"""Smart Turn v3 in PyTorch, for fine-tuning.

Pipecat only releases ONNX files (pipecat-ai/smart-turn-v3 has no safetensors / PyTorch checkpoint), so
we rebuild the architecture of their train.py (github.com/pipecat-ai/smart-turn @ 4e12f2bb,
`SmartTurnV3Model`: Whisper-Tiny encoder with max_source_positions=400, attention pooling, MLP head) and
copy the weights out of the fp32 ONNX export (`smart-turn-v3.2-gpu.onnx`). `load_onnx_weights` checks
that every parameter and buffer is filled; `scripts/finetune_smartturn.py check` compares the outputs
with onnxruntime.

Differences with upstream, on purpose:
- `forward` returns the **logit** (B,), not the sigmoid (the export wrapper adds the sigmoid back, so the
  ONNX contract is the same as Pipecat's: input_features (B, 80, 800) -> "logits" (B, 1) = P(complete)).
- no HF `WhisperPreTrainedModel` wrapper (no hub download needed: the config is Whisper-Tiny's, inline).
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import WhisperConfig
from transformers.models.whisper.modeling_whisper import WhisperEncoder

N_MELS, N_FRAMES = 80, 800


def whisper_tiny_config() -> WhisperConfig:
    """openai/whisper-tiny's encoder hyperparameters, with Smart Turn's 8 s window (400 positions)."""
    return WhisperConfig(
        num_mel_bins=N_MELS, d_model=384, encoder_layers=4, encoder_attention_heads=6, encoder_ffn_dim=1536,
        decoder_layers=4, decoder_attention_heads=6, decoder_ffn_dim=1536, activation_function="gelu",
        max_source_positions=400, dropout=0.0, attention_dropout=0.0, activation_dropout=0.0,
        encoder_layerdrop=0.0, scale_embedding=False,
    )


class SmartTurnTorch(nn.Module):
    """Same modules and parameter names as upstream SmartTurnV3Model (encoder.*, pool_attention.*, classifier.*)."""

    def __init__(self, config: WhisperConfig | None = None, attn: str = "sdpa"):
        super().__init__()
        config = config or whisper_tiny_config()
        config._attn_implementation = attn  # sdpa: 2x faster training than eager here; eager for export
        self.encoder = WhisperEncoder(config)
        h = config.d_model
        self.pool_attention = nn.Sequential(nn.Linear(h, 256), nn.Tanh(), nn.Linear(256, 1))
        self.classifier = nn.Sequential(
            nn.Linear(h, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1),
        )

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        """(B, 80, 800) log-mel -> (B,) logit of P(complete = shift)."""
        hidden = self.encoder(input_features=input_features).last_hidden_state
        w = torch.softmax(self.pool_attention(hidden), dim=1)
        pooled = torch.sum(hidden * w, dim=1)
        return self.classifier(pooled).reshape(-1)

    def set_attention(self, impl: str) -> SmartTurnTorch:
        """'eager' or 'sdpa' (same weights, same math)."""
        self.encoder.config._attn_implementation = impl
        for layer in self.encoder.layers:
            layer.self_attn.config._attn_implementation = impl
        return self

    def freeze_encoder(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad_(False)


class ProbWrapper(nn.Module):
    """ONNX contract of Pipecat's export: (B, 80, 800) -> (B, 1) probability, output named 'logits'."""

    def __init__(self, inner: SmartTurnTorch):
        super().__init__()
        self.inner = inner

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.inner(input_features)).reshape(-1, 1)


def onnx_initializers(path: Path | str) -> dict[str, tuple[np.ndarray, bool]]:
    """name -> (array, stored_transposed). Named initializers keep their torch names; the dynamo exporter
    folds `weight.T` of each nn.Linear into an anonymous initializer (val_N) feeding a MatMul, whose node
    metadata (pkg.torch.onnx.name_scopes) names the module: those are returned as `<module>.weight`, transposed."""
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(path))
    arrays = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    out = {k: (v, False) for k, v in arrays.items()}
    for node in m.graph.node:
        if node.op_type != "MatMul" or len(node.input) < 2 or node.input[1] not in arrays:
            continue
        meta = {p.key: p.value for p in node.metadata_props}
        if "aten.linear" not in meta.get("pkg.torch.onnx.fx_node", ""):
            continue
        scopes = [s.strip(" '\"") for s in meta.get("pkg.torch.onnx.name_scopes", "").strip("[]").split(",")]
        modules = [s for s in scopes if s.startswith("inner.") or s.startswith("encoder.")]
        if modules:
            out[max(modules, key=len) + ".weight"] = (arrays[node.input[1]], True)
    return out


def _normalise(name: str) -> str:
    for prefix in ("inner.", "model.", "_orig_mod."):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name


def load_onnx_weights(model: SmartTurnTorch, path: Path | str) -> dict:
    """Copy parameters/buffers from a torch-exported ONNX into `model`, matched by name (see
    onnx_initializers). Raises if any tensor of the model is not found or has the wrong shape."""
    inits = {_normalise(k): v for k, v in onnx_initializers(path).items()}
    state = model.state_dict()
    report = {"loaded": 0, "transposed": [], "missing": []}
    new = {}
    for name, t in state.items():
        if name not in inits:
            report["missing"].append(name)
            continue
        arr, transposed = inits[name]
        if transposed:
            arr = arr.T
            report["transposed"].append(name)
        if tuple(arr.shape) != tuple(t.shape):
            raise ValueError(f"{name}: shape {arr.shape} in ONNX vs {tuple(t.shape)} in the model")
        new[name] = torch.from_numpy(np.array(arr, copy=True)).to(t.dtype)
        report["loaded"] += 1
    if report["missing"]:
        raise KeyError(f"{len(report['missing'])} tensors not found in {path}: {report['missing'][:8]}")
    model.load_state_dict(new, strict=True)
    return report


def load_whisper_init(seed: int = 0) -> SmartTurnTorch:
    """Ablation: the same network, encoder from openai/whisper-tiny (positions cut to Smart Turn's 400), pooling and
    classifier freshly initialised (seeded). Tells how much Smart Turn's own training is worth on top of Whisper."""
    from transformers import WhisperModel

    torch.manual_seed(seed)
    model = SmartTurnTorch()
    enc = WhisperModel.from_pretrained("openai/whisper-tiny").encoder.state_dict()
    own = model.encoder.state_dict()
    for k, v in enc.items():
        if k == "embed_positions.weight":
            v = v[: own[k].shape[0]]
        if k not in own or own[k].shape != v.shape:
            raise ValueError(f"whisper-tiny tensor {k} {tuple(v.shape)} does not fit")
        own[k] = v
    missing = set(own) - set(enc)
    if missing:
        raise ValueError(f"not in whisper-tiny: {sorted(missing)}")
    model.encoder.load_state_dict(own)
    return model.eval()


def load_pretrained(onnx_path: Path | str | None = None) -> SmartTurnTorch:
    from turntaking.models.smartturn import model_path

    model = SmartTurnTorch()
    load_onnx_weights(model, onnx_path or model_path("gpu"))
    return model.eval()


def export_onnx(model: SmartTurnTorch, path: Path | str, opset: int = 18) -> Path:
    """fp32 ONNX with Pipecat's I/O names and a dynamic batch axis, exported like their train.py
    (torch.export-based exporter, opset 18, no constant folding at export)."""
    from torch.export import Dim

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = ProbWrapper(copy.deepcopy(model).set_attention("eager")).eval().cpu()
    x = torch.randn(2, N_MELS, N_FRAMES)
    torch.onnx.export(wrapper, (x,), str(path), input_names=["input_features"], output_names=["logits"],
                      dynamic_shapes={"input_features": {0: Dim.DYNAMIC}}, opset_version=opset,
                      do_constant_folding=False, external_data=False, dynamo=True, verbose=False)
    return path
