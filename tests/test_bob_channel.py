"""Bob channel simulator (turntaking.bob_channel): synthetic audio, no data needed."""

from __future__ import annotations

import numpy as np
import pytest
from turntaking import bob_channel as C

SR = 16_000


def speechlike(seconds: float = 2.0, silence_after: float = 0.2, seed: int = 0) -> np.ndarray:
    """Harmonic voice with a syllable envelope, then silence (a turn end at the decision point)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    f0 = 140 + 20 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    x = sum(np.sin(k * phase) / k for k in range(1, 15)) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t) ** 2)
    x = 0.1 * x / np.abs(x).max() + 0.001 * rng.standard_normal(len(t))
    return np.concatenate([x, np.zeros(int(silence_after * SR))]).astype(np.float32)


def test_same_length_and_deterministic_per_clip():
    ch = C.BobChannel()
    x = speechlike()
    y1, p1 = ch(x, key="a:1")
    y2, _ = ch(x, key="a:1")
    y3, _ = ch(x, key="a:2")
    assert y1.shape == x.shape and y1.dtype == np.float32
    assert np.array_equal(y1, y2) and not np.array_equal(y1, y3)
    assert 0.5 <= p1.distance_m <= 2.0 and 5 <= p1.snr_db <= 25 and p1.noise in ("pink", "hvac")  # no babble pool
    assert p1.columns()["sim_stages"] == ",".join(C.STAGES)


def test_opus_round_trip_runs_at_bobs_uplink_settings():
    x = speechlike(3.0, silence_after=1.0)
    y, stats = C.opus_round_trip(x)
    assert y.shape == x.shape
    assert 8 < stats["opus_kbps_active"] < 22  # auto = 17 kbps target at 16 kHz / 60 ms; VBR goes lower on easy audio
    assert stats["opus_kbps"] < stats["opus_kbps_active"]
    assert stats["opus_dtx_frames"] >= 8  # DTX: 1-byte packets in the silence
    d = 104  # Opus lookahead: the decoded voice comes 6.5 ms late, as in the robot
    assert np.corrcoef(x[2000:SR * 3 - d], y[2000 + d:SR * 3])[0, 1] > 0.9  # still the same voice


def test_noise_is_at_the_requested_snr():
    ch = C.BobChannel(snr_db=10.0, noise="pink", stages=("noise",))
    x = speechlike(2.0, silence_after=0.0)
    y, _ = ch(x, key="k")
    noise = y - x
    snr = 20 * np.log10(C.active_rms(x, SR) / np.sqrt(np.mean(noise**2)))
    assert snr == pytest.approx(10.0, abs=0.5)


def test_reverb_grows_with_distance():
    rng = np.random.default_rng(0)
    near = C.synthetic_rir(SR, 0.5, 0.5, 60, rng)
    far = C.synthetic_rir(SR, 2.0, 0.5, 60, rng)

    def drr(h):
        k = int(np.argmax(np.abs(h)))
        return 10 * np.log10(h[k] ** 2 / np.sum(np.delete(h, k) ** 2))

    assert drr(near) - drr(far) == pytest.approx(12.0, abs=2.0)  # 20 log10(2 / 0.5)


def test_the_room_and_mic_never_use_the_future():
    """Room and mic filters are causal, so the clip still ends at the decision point. (Levels are set
    per clip, so the two differ by a gain: a talker level, not information from the future.)"""
    ch = C.BobChannel(stages=("room", "mic"), adc_noise_dbfs=-200.0)
    a = speechlike(2.0, silence_after=0.0)
    b = a.copy()
    b[SR:] = 0
    ya, _ = ch(a, key="same")
    yb, _ = ch(b, key="same")
    pa, pb = ya[: SR - 1].astype(float), yb[: SR - 1].astype(float)
    gain = np.dot(pa, pb) / np.dot(pb, pb)
    assert np.max(np.abs(pa - gain * pb)) < 3 / 32768  # 16-bit rounding aside


def test_babble_uses_other_clips():
    ch = C.BobChannel(noise="babble", babble=[speechlike(1.0, seed=i) for i in range(3)])
    y, p = ch(speechlike(), key="b")
    assert p.noise == "babble" and np.isfinite(y).all()
