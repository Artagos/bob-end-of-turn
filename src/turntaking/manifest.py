"""Manifests: one parquet per source, one row per pause (see README "Manifest schema").

    from turntaking.manifest import load_manifest, load_audio, audio_file
    df = load_manifest("data/manifests/smartturn.parquet")
    wav = load_audio(audio_file(df.iloc[0]))
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

# The project folder (ml/turn-taking): audio_path is relative to it.
ROOT = Path(__file__).resolve().parents[2]
SR = 16_000
SPLITS = ("train", "val", "test")

# column -> kind ("str", "int", "float"), straight from the README.
SCHEMA = {
    "id": "str",
    "source": "str",
    "split": "str",
    "audio_path": "str",
    "label": "int",
    "pause_ms": "float",
    "decision_ms": "float",
    "speaker": "str",
    "session": "str",
    "language": "str",
    "text": "str",
}


class ManifestError(ValueError):
    """The manifest does not follow the README schema."""


def validate(df: pd.DataFrame, check_files: bool = False, root: Path | str | None = None) -> pd.DataFrame:
    """Check a manifest against the schema; return a cleaned copy (dtypes fixed). Raises ManifestError."""
    problems = []
    missing = [c for c in SCHEMA if c not in df.columns]
    if missing:
        raise ManifestError(f"missing columns: {missing} (have {list(df.columns)})")
    df = df.copy()
    for col, kind in SCHEMA.items():
        if kind == "str":
            if df[col].isna().any() and col in ("id", "source", "split", "audio_path"):
                problems.append(f"{col}: {df[col].isna().sum()} missing values")
            df[col] = df[col].fillna("").astype(str)
        elif kind == "float":
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    if not df["label"].isin([0, 1]).all():
        bad = df.loc[~df["label"].isin([0, 1]), "label"].unique()[:5]
        problems.append(f"label must be 0 (hold) or 1 (shift), found {list(bad)}")
    else:
        df["label"] = df["label"].astype(int)
    if df["id"].duplicated().any():
        problems.append(f"id: {df['id'].duplicated().sum()} duplicates, e.g. {df.loc[df['id'].duplicated(), 'id'].iloc[0]!r}")
    bad_prefix = pd.Series([not i.startswith(s + ":") for i, s in zip(df["id"], df["source"])], index=df.index)
    if bad_prefix.any():
        problems.append(f"id must start with '<source>:', e.g. {df.loc[bad_prefix, 'id'].iloc[0]!r}")
    bad_split = ~df["split"].isin(SPLITS)
    if bad_split.any():
        problems.append(f"split must be one of {SPLITS}, found {sorted(df.loc[bad_split, 'split'].unique())[:5]}")
    if df["decision_ms"].isna().any():
        problems.append("decision_ms: missing values (use 200 if unsure)")
    if (df["pause_ms"] < 0).any():
        problems.append("pause_ms: negative values")
    # Splits must be grouped by speaker OR by session: at least one of them must not leak.
    leaks = {col: group_leaks(df, col) for col in ("speaker", "session")}
    if leaks["speaker"] and leaks["session"]:
        problems.append(f"both speakers and sessions span several splits (split by speaker or session, never by "
                        f"example): speakers {leaks['speaker'][:3]}, sessions {leaks['session'][:3]}")
    if check_files:
        paths = df["audio_path"].map(lambda p: resolve(p, root))
        absent = paths[~paths.map(Path.exists)]
        if len(absent):
            problems.append(f"{len(absent)} audio files not found, e.g. {absent.iloc[0]}")
    if problems:
        raise ManifestError("invalid manifest:\n  - " + "\n  - ".join(problems))
    return df


def group_leaks(df: pd.DataFrame, col: str) -> list[str]:
    """Non-empty values of `col` (speaker/session) that appear in more than one split."""
    known = df[df[col] != ""]
    n_splits = known.groupby(col)["split"].nunique()
    return sorted(n_splits[n_splits > 1].index)


def load_manifest(path: Path | str, check_files: bool = False, root: Path | str | None = None) -> pd.DataFrame:
    """Read and validate a manifest parquet."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")
    return validate(pd.read_parquet(path), check_files=check_files, root=root)


def resolve(audio_path: str, root: Path | str | None = None) -> Path:
    """audio_path is relative to the project folder (or absolute)."""
    p = Path(audio_path)
    return p if p.is_absolute() else Path(root or ROOT) / p


def audio_file(row: pd.Series, root: Path | str | None = None) -> Path:
    return resolve(row["audio_path"], root)


def load_audio(path: Path | str) -> np.ndarray:
    """Read a clip as 16 kHz mono float32 in [-1, 1]."""
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SR:
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return wav.astype(np.float32)


def group_column(df: pd.DataFrame) -> pd.Series:
    """Grouping key for splits/CV: speaker if known, else session, else the example id."""
    g = df["speaker"].where(df["speaker"] != "", df["session"])
    return g.where(g != "", df["id"])


def grouped_split(df: pd.DataFrame, fractions=(0.8, 0.1, 0.1), seed: int = 0) -> pd.Series:
    """Assign train/val/test by group (see group_column) so no group spans two splits.

    Fractions are of groups, not of examples."""
    groups = group_column(df)
    uniq = np.array(sorted(groups.unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    cuts = np.cumsum(np.array(fractions) / sum(fractions) * len(uniq)).round().astype(int)
    split_of = {}
    for i, g in enumerate(uniq):
        split_of[g] = SPLITS[int(np.searchsorted(cuts, i, side="right"))]
    return groups.map(split_of).rename("split")


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Examples and shift rate per split (handy in notebooks)."""
    return df.groupby("split").agg(n=("id", "size"), shift_rate=("label", "mean"),
                                   pause_known=("pause_ms", lambda s: s.notna().mean()))


def drop_leak(df: pd.DataFrame) -> pd.DataFrame:
    """Drop examples whose clip already contains the next speaker (AMI: next_other_ms < decision_ms).

    Bob never hears the other party before he answers, so those clips are a shortcut. No-op without the column."""
    if "next_other_ms" not in df.columns:
        return df
    return df[~(df["next_other_ms"] < df["decision_ms"])]
