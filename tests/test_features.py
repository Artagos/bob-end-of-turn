import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from turntaking import features as F
from turntaking.manifest import ManifestError, grouped_split, load_audio, load_manifest, validate

PROJECT = Path(__file__).resolve().parents[1]


def test_manifest_loads_and_validates(synth_root):
    man = load_manifest(synth_root / "data/manifests/synth.parquet", check_files=True, root=synth_root)
    assert set(man["split"]) == {"train", "val", "test"}
    wav = load_audio(synth_root / man["audio_path"].iloc[0])
    assert wav.dtype == np.float32 and wav.ndim == 1


@pytest.mark.parametrize("breakage, message", [
    (lambda d: d.drop(columns="pause_ms"), "missing columns"),
    (lambda d: d.assign(label=2), "label must be"),
    (lambda d: d.assign(split="dev"), "split must be"),
    (lambda d: d.assign(id="synth:same"), "duplicates"),
    (lambda d: d.assign(id=d["id"].str.replace("synth:", "x:")), "<source>:"),
    (lambda d: d.assign(split=np.where(np.arange(len(d)) % 5, "train", "test")), "split by speaker or session"),
])
def test_manifest_errors(synth_root, breakage, message):
    man = pd.read_parquet(synth_root / "data/manifests/synth.parquet")
    with pytest.raises(ManifestError, match=message):
        validate(breakage(man))


def test_grouped_split_keeps_groups_together(synth_root):
    man = load_manifest(synth_root / "data/manifests/synth.parquet")
    split = grouped_split(man, (0.6, 0.2, 0.2), seed=1)
    assert (man.assign(split=split).groupby("speaker")["split"].nunique() == 1).all()


def test_load_audio_resamples_and_mixes(tmp_path):
    stereo = np.random.default_rng(0).normal(0, 0.1, (8000, 2)).astype(np.float32)
    sf.write(tmp_path / "a.wav", stereo, 8000)
    wav = load_audio(tmp_path / "a.wav")
    assert wav.dtype == np.float32 and abs(len(wav) - 16000) <= 2


def test_text_features():
    assert F.text_features("I want to go and")["last_is_conj"] == 1
    assert F.text_features("so um")["last_is_filler"] == 1
    t = F.text_features("What time is it?")
    assert t["first_is_qstart"] == 1 and t["ends_qmark"] == 1 and t["n_words"] == 4
    assert F.text_features("")["has_text"] == 0 and np.isnan(F.text_features("")["n_words"])


def test_audio_features_follow_the_synthetic_cues(synth_root):
    man = load_manifest(synth_root / "data/manifests/synth.parquet")
    out = synth_root / "data/features/synth.parquet"
    feats = F.build(man, out, workers=2, root=synth_root)
    assert list(feats.columns) == F.COLUMNS and len(feats) == len(man)
    by = feats.merge(man[["id", "label"]]).groupby("label").median(numeric_only=True)
    assert by.loc[1, "f0_final_slope"] < by.loc[0, "f0_final_slope"]  # shifts fall
    assert by.loc[1, "last_seg_rel"] > by.loc[0, "last_seg_rel"]  # and are lengthened
    assert by.loc[1, "energy_slope_end"] < by.loc[0, "energy_slope_end"]  # and fade
    assert feats["trail_sil_ms"].between(100, 300).mean() > 0.9  # clips end with ~200 ms of silence
    # Cached: a second call computes nothing new and returns the same values.
    pd.testing.assert_frame_equal(F.build(man, out, workers=1, root=synth_root), feats)


def test_silence_gives_nans_not_errors():
    f = F.audio_features(np.zeros(16000, dtype=np.float32))
    assert set(f) == set(F.AUDIO_FEATURES) and np.isnan(f["f0_final_slope"])


def test_train_classical_smoke(synth_root):
    subprocess.run([sys.executable, str(PROJECT / "scripts/train_classical.py"), "--train", "synth",
                    "--models", "lr,lgbm", "--root", str(synth_root), "--workers", "2"],
                   check=True, capture_output=True)
    preds = pd.read_parquet(synth_root / "data/preds/lgbm__synth.parquet")
    assert preds["p_shift"].between(0, 1).all() and preds["id"].str.startswith("synth:").all()
    assert (synth_root / "runs/classical/synth/importance_lgbm.csv").exists()


def test_trim_silence():
    wav = np.ones(16000, dtype=np.float32)
    assert len(F.trim_silence(wav, decision_ms=700, keep_ms=200)) == 16000 - 8000
    assert len(F.trim_silence(wav, decision_ms=100, keep_ms=200)) == 16000  # less silence than kept: untouched
