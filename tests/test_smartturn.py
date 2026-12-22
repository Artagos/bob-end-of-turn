"""Smart Turn conversion and preprocessing, offline (synthetic audio, no network, no model file)."""

from __future__ import annotations

import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from turntaking import data_smartturn as D
from turntaking.manifest import validate
from turntaking.models.smartturn import truncate_audio_to_last_n_seconds

SR = 16_000


def tone(seconds: float, silence_after: float = 0.0, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    x = amp * np.sin(2 * np.pi * 220 * t)
    return np.concatenate([x, np.zeros(int(silence_after * SR))]).astype(np.float32)


def flac_bytes(x: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, x, SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def test_trailing_silence_and_truncation():
    x = tone(1.0, silence_after=0.3)
    assert abs(D.trailing_silence_energy_ms(x) - 300) <= 20
    assert D.trailing_silence_energy_ms(tone(1.0)) <= 15
    long = tone(10.0, silence_after=0.5)
    cut = D.truncate_last(long)
    assert len(cut) == 8 * SR and np.array_equal(cut, long[-8 * SR:])
    assert len(D.truncate_last(x)) == len(x)  # never pads
    # model-side: zero padding goes at the beginning
    padded = truncate_audio_to_last_n_seconds(x)
    assert len(padded) == 8 * SR and np.all(padded[: 8 * SR - len(x)] == 0)
    assert np.array_equal(padded[-len(x):], x)


def test_convert_parquet_to_manifest(tmp_path):
    rows = [
        {"audio": {"bytes": flac_bytes(tone(1.0, 0.25)), "path": "a.flac"}, "id": "aaaa-1", "language": "eng",
         "endpoint_bool": True, "midfiller": None, "endfiller": None, "synthetic": False, "dataset": "liva_1"},
        {"audio": {"bytes": flac_bytes(tone(9.0, 0.5)), "path": "b.flac"}, "id": "bbbb-2", "language": "spa",
         "endpoint_bool": False, "midfiller": True, "endfiller": False, "synthetic": True, "dataset": "chirp3_1"},
        {"audio": {"bytes": flac_bytes(tone(1.0, 0.2)), "path": "c.flac"}, "id": "cccc-3", "language": "fra",
         "endpoint_bool": True, "midfiller": False, "endfiller": False, "synthetic": True, "dataset": "chirp3_1"},
    ]
    src = tmp_path / "shard.parquet"
    pq.write_table(pa.Table.from_pylist(rows), src)

    # language filter keeps audio bytes untouched
    filtered = tmp_path / "filtered.parquet"
    assert D.filter_shard(src, filtered, {"eng", "spa"}) == 2
    assert [r["id"] for r in D.iter_rows(filtered)] == ["aaaa-1", "bbbb-2"]

    out = D.convert_rows(D.iter_rows(src), "test", tmp_path / "clips", tmp_path)
    df = validate(D.finalize_manifest(out), check_files=True, root=tmp_path)
    df = df.set_index("id")
    assert list(df["label"][["smartturn:aaaa-1", "smartturn:bbbb-2"]]) == [1, 0]
    assert set(df["split"]) == {"test"} and df["pause_ms"].isna().all()
    assert df.loc["smartturn:bbbb-2", "language"] == "es" and df.loc["smartturn:bbbb-2", "language_iso3"] == "spa"
    assert abs(df.loc["smartturn:aaaa-1", "decision_ms"] - 250) <= 20
    assert abs(df.loc["smartturn:bbbb-2", "decision_ms"] - 500) <= 20
    wav, sr = sf.read(tmp_path / df.loc["smartturn:bbbb-2", "audio_path"])
    assert sr == SR and len(wav) == 8 * SR  # 9.5 s clip truncated to the last 8 s
    assert df.loc["smartturn:bbbb-2", "orig_duration_s"] == 9.5

    train = D.convert_rows(D.iter_rows(src), "train", tmp_path / "clips", tmp_path, val_frac=0.5)
    assert {r["split"] for r in train} <= {"train", "val"}
    assert [r["split"] for r in train] == [D.val_split_of(i, 0.5) for i in ("aaaa-1", "bbbb-2", "cccc-3")]
