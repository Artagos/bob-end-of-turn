"""Training/eval tables and a torch Dataset for fine-tuning Smart Turn (scripts/finetune_smartturn.py).

A *table* has one row per clip: id, path (absolute), label, cut_ms (trailing audio to drop before the
features), kind (ami / smartturn), source, pause (key shared by the channel versions of one AMI pause).

Training mix (see reports/finetune.md):
- AMI train pauses (next-speaker leak dropped), each as 3 clips: ami_array, ami_headset, ami_headset_bobsim;
  `n_ami` samples **pauses** (all three versions of a sampled pause go in, so the curve counts real events);
- a Smart Turn train slice of `st_ratio` x the AMI clip count, half clean, half through the Bob simulator
  (`smartturn_bobsim_train`), trailing silence cut to 200 ms (Bob decides at 200 ms; in Smart Turn longer
  silence goes with "complete", a shortcut).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from turntaking.manifest import ROOT, drop_leak, load_manifest, resolve

SR = 16_000
SECONDS = 8
AMI_TRAIN_SOURCES = ("ami_array", "ami_headset", "ami_headset_bobsim")
AMI_VAL_SOURCES = ("ami_array", "ami_headset_bobsim")
TRIM_MS = 200.0


def pause_key(df: pd.DataFrame) -> pd.Series:
    """The pause an AMI row belongs to, shared by its array / headset / Bob-sim versions."""
    orig = df["orig_id"] if "orig_id" in df.columns else df["id"]
    orig = orig.fillna(df["id"]) if "orig_id" in df.columns else orig
    return orig.str.split(":", n=1).str[1]


def _table(df: pd.DataFrame, kind: str, cut_ms: np.ndarray | None = None) -> pd.DataFrame:
    return pd.DataFrame({
        "id": df["id"].to_numpy(),
        "path": [str(resolve(p)) for p in df["audio_path"]],
        "label": df["label"].to_numpy(int),
        "cut_ms": np.zeros(len(df)) if cut_ms is None else cut_ms,
        "kind": kind,
        "source": df["source"].to_numpy(),
        "pause": pause_key(df).to_numpy() if kind == "ami" else df["id"].to_numpy(),
    })


def trim_cut_ms(df: pd.DataFrame, keep_ms: float = TRIM_MS) -> np.ndarray:
    """ms of trailing silence to drop so that at most `keep_ms` remain (from the manifest's decision_ms)."""
    return np.clip(df["decision_ms"].to_numpy(float) - keep_ms, 0, None)


def ami_table(split: str, sources=AMI_TRAIN_SOURCES, manifests: Path | str = ROOT / "data/manifests") -> pd.DataFrame:
    parts = []
    for s in sources:
        m = drop_leak(load_manifest(Path(manifests) / f"{s}.parquet"))
        parts.append(_table(m[m["split"] == split], "ami"))
    return pd.concat(parts, ignore_index=True)


def sample_pauses(table: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    """Keep all channel versions of `n` randomly chosen pauses (None or >= available: all)."""
    keys = np.array(sorted(table["pause"].unique()))
    if n is None or n >= len(keys):
        return table
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(keys, size=n, replace=False))
    return table[table["pause"].isin(chosen)].reset_index(drop=True)


def smartturn_slice(n: int, seed: int, manifests: Path | str = ROOT / "data/manifests") -> pd.DataFrame:
    """n Smart Turn train clips: half clean (from smartturn), half Bob-sim (smartturn_bobsim_train),
    drawn from different pauses where possible; trailing silence cut to 200 ms."""
    manifests = Path(manifests)
    rng = np.random.default_rng(seed + 1000)
    sim_path = manifests / "smartturn_bobsim_train.parquet"
    n_sim = n // 2 if sim_path.exists() else 0
    clean = load_manifest(manifests / "smartturn.parquet")
    clean = clean[clean["split"] == "train"]
    parts = []
    used: set[str] = set()
    if n_sim:
        sim = load_manifest(sim_path)
        sim = sim[sim["split"] == "train"]
        sim = sim.iloc[rng.permutation(len(sim))[: min(n_sim, len(sim))]]
        used = set(sim["orig_id"])
        parts.append(_table(sim, "smartturn", trim_cut_ms(sim)))
    rest = clean[~clean["id"].isin(used)]
    rest = rest.iloc[rng.permutation(len(rest))[: n - sum(len(p) for p in parts)]]
    parts.append(_table(rest, "smartturn", trim_cut_ms(rest)))
    return pd.concat(parts, ignore_index=True)


def training_table(n_ami: int | None = None, st_ratio: float = 0.7, seed: int = 0,
                   manifests: Path | str = ROOT / "data/manifests") -> pd.DataFrame:
    ami = sample_pauses(ami_table("train", manifests=manifests), n_ami, seed)
    n_st = int(round(st_ratio * len(ami)))
    parts = [ami] + ([smartturn_slice(n_st, seed, manifests)] if n_st else [])
    return pd.concat(parts, ignore_index=True)


def eval_table(source: str, splits=("val", "test"), manifests: Path | str = ROOT / "data/manifests",
               leak: bool = True) -> pd.DataFrame:
    """Rows to score for a prediction file. Leaky AMI rows are kept (the evaluator's --drop-leak removes
    them), unless leak=False."""
    m = load_manifest(Path(manifests) / f"{source}.parquet")
    if not leak:
        m = drop_leak(m)
    m = m[m["split"].isin(splits)]
    return _table(m, "ami" if source.startswith("ami") else "smartturn")


# ---------------------------------------------------------------------------------------------- audio
def window(wav: np.ndarray, cut_ms: float = 0.0) -> np.ndarray:
    """Drop `cut_ms` from the end, then Smart Turn's window: the last 8 s, zero-padded at the start."""
    n = int(round(cut_ms * SR / 1000))
    if 0 < n < len(wav):
        wav = wav[: len(wav) - n]
    m = SECONDS * SR
    if len(wav) >= m:
        return wav[-m:]
    return np.pad(wav, (m - len(wav), 0))


class FeatureMaker:
    """Exactly the features of turntaking.models.smartturn.SmartTurnV3.features (Pipecat's inference.py)."""

    def __init__(self):
        from transformers import WhisperFeatureExtractor

        self.fe = WhisperFeatureExtractor(chunk_length=SECONDS)

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        out = self.fe(wav.astype(np.float32), sampling_rate=SR, return_tensors="np", padding="max_length",
                      max_length=SECONDS * SR, truncation=True, do_normalize=True)
        return out.input_features[0].astype(np.float32)  # (80, 800)


class ClipDataset:
    """torch-style Dataset over a table: (features (80, 800) float32, label, index)."""

    def __init__(self, table: pd.DataFrame):
        self.paths = table["path"].tolist()
        self.labels = table["label"].to_numpy(np.float32)
        self.cuts = table["cut_ms"].to_numpy(float)
        self._fm = None

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        from turntaking.manifest import load_audio

        if self._fm is None:  # one per worker process
            self._fm = FeatureMaker()
        x = self._fm(window(load_audio(self.paths[i]), self.cuts[i]))
        return x, self.labels[i], i


def pos_weight(labels: np.ndarray) -> float:
    """neg/pos over the whole training table (upstream uses it per batch; same expectation, less noise)."""
    pos = float(np.sum(labels == 1))
    return float(np.clip((len(labels) - pos) / max(pos, 1.0), 0.1, 10.0))
