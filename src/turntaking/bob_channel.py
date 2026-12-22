"""Bob channel simulator: clean 16 kHz clips -> audio that sounds like it went through Bob.

Purpose: estimate the domain gap (public data vs. what Bob's brain hears) before there is much real
Bob data. Assumptions and sources: reports/bob_channel.md. The chain, in order:

1. room      16 -> 24 kHz (the robot's codec rate), then a synthetic room impulse response: direct path +
             early reflections + exponentially decaying diffuse tail (RT60), with the direct-to-reverberant
             ratio set by the talker's distance (0.5-2 m) against the room's critical distance.
2. noise     office noise at an SNR against the speech level: pink, HVAC (brown + mains hum), or babble
             (other clips of the manifest, reverberated from farther away), or WAVs from ``noise_dir``.
3. mic       the CoreS3's analog MEMS mic + ES7210 ADC: a high-pass (small port/enclosure), a mild
             presence peak, a level set by the fixed analog gain (37.5 dB), the ADC's noise floor,
             clipping at full scale, 16-bit.
4. resample  24 -> 16 kHz with a low-quality resampler (the firmware's esp_ae_rate_cvt, complexity 2,
             "speed").
5. afe       nothing: in Bob's listening state the AFE runs with noise suppression, AGC and AEC off
             (``ns_init=false``, ``agc_init=false``, AEC only with the wake word / device AEC, both off).
6. opus      a real libopus round trip at the firmware's uplink settings: 16 kHz mono, 60 ms frames,
             bitrate auto (~17 kbps), VBR, complexity 0, DTX on, application AUDIO, no FEC; decoded like
             the brain (``opuslib_next.Decoder(16000, 1)``), every packet including 1-byte DTX ones.
7. listener  the brain's per-frame DC removal (512-sample frames), as ``Listener.feed`` does.

The output has the clip's length and still ends at the decision point: everything is causal (reverb
tails only come from the past; Opus's 6.5 ms delay is kept, as in the robot).
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

import numpy as np
import opuslib_next as opus
import soxr
from scipy import signal

SR = 16_000
DEVICE_SR = 24_000  # ES7210 + AW88298 share one I2S bus at the speaker rate
OPUS_FRAME = 960  # 60 ms at 16 kHz
LISTENER_FRAME = 512
STAGES = ("room", "noise", "mic", "resample", "opus", "listener")
WARMUP_S = 0.5  # noise-only lead-in so the Opus encoder (and DTX) start warm; cut off afterwards


@dataclass
class ChannelParams:
    """One clip's draw. Fixed values (not None) in `BobChannel` override the random draw."""

    distance_m: float = 1.0
    rt60_s: float = 0.45
    room_volume_m3: float = 60.0
    snr_db: float = 15.0
    noise: str = "pink"           # pink | hvac | babble | file
    hpf_hz: float = 150.0
    presence_db: float = 2.0
    level_dbfs: float = -26.0     # active-speech RMS after the analog gain
    adc_noise_dbfs: float = -78.0  # ADC + mic self-noise floor (RMS)
    stages: tuple[str, ...] = STAGES
    extra: dict = field(default_factory=dict)

    def columns(self) -> dict:
        d = asdict(self)
        d.pop("extra")
        d["stages"] = ",".join(d["stages"])
        out = {f"sim_{k}": v for k, v in d.items()}
        out.update({f"sim_{k}": v for k, v in self.extra.items()})
        return out


# ---------- stages ----------

def critical_distance(volume_m3: float, rt60_s: float) -> float:
    """Sabine: the distance where direct and reverberant energy are equal (omni source and mic)."""
    return 0.057 * np.sqrt(volume_m3 / rt60_s)


def synthetic_rir(sr: int, distance_m: float, rt60_s: float, volume_m3: float, rng: np.random.Generator) -> np.ndarray:
    """Direct path + a few early reflections + a diffuse exponential tail (high frequencies decay faster).
    Scaled so the direct-to-reverberant energy ratio is (critical distance / distance)^2."""
    n = int(sr * min(1.5 * rt60_s, 1.2))
    t = np.arange(n) / sr
    direct_at = int(sr * distance_m / 343.0)
    # diffuse tail: Gaussian noise with a 60 dB decay over rt60, starting a few ms after the direct sound
    onset = direct_at + int(sr * 0.002)
    tail = rng.standard_normal(n) * np.exp(-6.91 * t / rt60_s)
    tail[:onset] = 0
    # frequency-dependent decay: a low-passed copy decays slower than the full band
    b, a = signal.butter(2, 3000 / (sr / 2))
    low = signal.lfilter(b, a, tail)
    hi = tail - low
    hi *= np.exp(-6.91 * t * (1 / (0.6 * rt60_s) - 1 / rt60_s))  # above ~3 kHz: RT60 x 0.6
    tail = low + hi
    # early reflections (floor, desk, walls): sparse taps 2-30 ms after the direct sound
    for _ in range(6):
        k = direct_at + int(sr * rng.uniform(0.002, 0.03))
        if k < n:
            tail[k] += rng.uniform(-0.6, 0.6)
    drr = (critical_distance(volume_m3, rt60_s) / distance_m) ** 2
    tail *= np.sqrt(1.0 / (drr * np.sum(tail**2) + 1e-20))
    h = tail
    h[direct_at] += 1.0
    return h / np.max(np.abs(h))


def active_rms(x: np.ndarray, sr: int, floor_db: float = -35.0) -> float:
    """RMS over 20 ms frames within `floor_db` of the loudest one (a crude active-speech level)."""
    n = int(sr * 0.02)
    m = len(x) // n
    if m == 0:
        return float(np.sqrt(np.mean(x**2)) + 1e-12)
    e = np.mean(x[: m * n].reshape(m, n) ** 2, axis=1)
    keep = e >= e.max() * 10 ** (floor_db / 10)
    return float(np.sqrt(np.mean(e[keep])) + 1e-12)


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec))
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0
    return np.fft.irfft(spec, n)


def hvac_noise(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    brown = np.cumsum(rng.standard_normal(n))
    brown = signal.lfilter([1, -1], [1, -0.995], brown)  # remove the drift, keep the rumble
    t = np.arange(n) / sr
    hum = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) / (i + 1) for i, f in enumerate((50, 100, 150)))
    pink = pink_noise(n, rng)
    return brown / (np.std(brown) + 1e-12) + 0.3 * hum + 0.3 * pink / (np.std(pink) + 1e-12)


def fit(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Loop or cut `x` to n samples from a random offset."""
    if len(x) == 0:
        return np.zeros(n)
    reps = int(np.ceil((n + len(x)) / len(x)))
    y = np.tile(x, reps)
    o = rng.integers(0, len(x))
    return y[o: o + n]


def mic_colour(x: np.ndarray, sr: int, hpf_hz: float, presence_db: float) -> np.ndarray:
    sos = signal.butter(2, hpf_hz / (sr / 2), "highpass", output="sos")
    y = signal.sosfilt(sos, x)
    if presence_db:
        b, a = peaking(sr, 4000.0, presence_db, q=1.0)
        y = signal.lfilter(b, a, y)
    return y


def peaking(sr: int, f0: float, gain_db: float, q: float) -> tuple[np.ndarray, np.ndarray]:
    """RBJ cookbook peaking EQ."""
    a_ = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * q)
    b = np.array([1 + alpha * a_, -2 * np.cos(w0), 1 - alpha * a_])
    a = np.array([1 + alpha / a_, -2 * np.cos(w0), 1 - alpha / a_])
    return b / a[0], a / a[0]


def opus_round_trip(x: np.ndarray) -> tuple[np.ndarray, dict]:
    """16 kHz float -> Opus packets at the firmware's settings -> PCM as the brain decodes it."""
    enc = opus.Encoder(SR, 1, opus.APPLICATION_AUDIO)
    enc.bitrate = opus.AUTO   # ESP_OPUS_BITRATE_AUTO
    enc.complexity = 0
    enc.vbr = 1
    enc.dtx = 1
    enc.inband_fec = 0
    dec = opus.Decoder(SR, 1)
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    pad = (-len(pcm)) % OPUS_FRAME
    pcm = np.concatenate([pcm, np.zeros(pad, np.int16)])
    out, sizes = [], []
    for i in range(0, len(pcm), OPUS_FRAME):
        packet = enc.encode(pcm[i: i + OPUS_FRAME].tobytes(), OPUS_FRAME)
        sizes.append(len(packet))
        out.append(np.frombuffer(dec.decode(packet, OPUS_FRAME), np.int16))
    y = np.concatenate(out).astype(np.float32)[: len(x)] / 32768.0
    sizes = np.array(sizes)
    active = sizes[sizes > 2]  # DTX sends 1-byte packets in silence
    return y, {"opus_kbps": float(sizes.mean() * 8 / 0.06 / 1000),
               "opus_kbps_active": float(active.mean() * 8 / 0.06 / 1000) if len(active) else 0.0,
               "opus_dtx_frames": int((sizes <= 2).sum())}


def listener_dc(x: np.ndarray) -> np.ndarray:
    n = len(x) // LISTENER_FRAME * LISTENER_FRAME
    y = x.copy()
    frames = y[:n].reshape(-1, LISTENER_FRAME)
    frames -= frames.mean(axis=1, keepdims=True)
    return y


# ---------- the channel ----------

@dataclass
class BobChannel:
    """Random per-clip conditions (seeded by clip id), or fixed ones (set the field)."""

    distance_m: tuple[float, float] | float = (0.5, 2.0)
    rt60_s: tuple[float, float] | float = (0.3, 0.7)
    room_volume_m3: tuple[float, float] | float = (30.0, 120.0)
    snr_db: tuple[float, float] | float = (5.0, 25.0)
    noise: tuple[str, ...] | str = ("pink", "hvac", "babble")
    hpf_hz: tuple[float, float] | float = (100.0, 250.0)
    presence_db: tuple[float, float] | float = (0.0, 4.0)
    level_dbfs: tuple[float, float] | float = (-34.0, -18.0)
    adc_noise_dbfs: float = -78.0
    stages: tuple[str, ...] = STAGES
    seed: int = 0
    babble: list[np.ndarray] = field(default_factory=list)   # 16 kHz clips to mix as babble
    noise_files: list[np.ndarray] = field(default_factory=list)  # 16 kHz recorded noise

    def draw(self, key: str) -> tuple[ChannelParams, np.random.Generator]:
        h = int.from_bytes(hashlib.sha1(f"{self.seed}:{key}".encode()).digest()[:8], "little")
        rng = np.random.default_rng(h)

        def pick(v):
            if isinstance(v, tuple) and v and isinstance(v[0], str):
                return str(rng.choice(v))
            if isinstance(v, tuple):
                return float(rng.uniform(*v))
            return v

        noise = pick(self.noise)
        if (noise == "babble" and not self.babble) or (noise == "file" and not self.noise_files):
            noise = "pink"
        p = ChannelParams(
            distance_m=pick(self.distance_m), rt60_s=pick(self.rt60_s), room_volume_m3=pick(self.room_volume_m3),
            snr_db=pick(self.snr_db), noise=noise, hpf_hz=pick(self.hpf_hz), presence_db=pick(self.presence_db),
            level_dbfs=pick(self.level_dbfs), adc_noise_dbfs=self.adc_noise_dbfs, stages=tuple(self.stages),
        )
        return p, rng

    def __call__(self, x: np.ndarray, key: str = "") -> tuple[np.ndarray, ChannelParams]:
        """x: 16 kHz mono float32 clip. Returns the Bob-like clip (same length) and the draw."""
        p, rng = self.draw(key)
        s = set(p.stages)
        n_out = len(x)
        warm = int(WARMUP_S * SR)
        x = np.concatenate([np.zeros(warm), np.asarray(x, np.float64)])
        y = soxr.resample(x, SR, DEVICE_SR, "HQ") if "resample" in s else x
        sr = DEVICE_SR if "resample" in s else SR
        speech_level = active_rms(y, sr)

        if "room" in s:
            h = synthetic_rir(sr, p.distance_m, p.rt60_s, p.room_volume_m3, rng)
            y = signal.fftconvolve(y, h)[: len(y)]
            y *= speech_level / active_rms(y, sr)  # keep the talker's level; distance acts through the DRR
        if "noise" in s:
            nz = self._noise(p, len(y), sr, rng)
            nz *= active_rms(y, sr) / (np.sqrt(np.mean(nz**2)) + 1e-12) * 10 ** (-p.snr_db / 20)
            y = y + nz
        if "mic" in s:
            y = mic_colour(y, sr, p.hpf_hz, p.presence_db)
            y *= 10 ** (p.level_dbfs / 20) / active_rms(y, sr)
            y = y + rng.standard_normal(len(y)) * 10 ** (p.adc_noise_dbfs / 20)
            y = np.round(np.clip(y, -1, 32767 / 32768) * 32768) / 32768  # ADC full scale, 16 bit
        if "resample" in s:
            y = soxr.resample(y, DEVICE_SR, SR, "LQ")
            if len(y) < len(x):
                y = np.concatenate([y, np.zeros(len(x) - len(y))])
            y = y[: len(x)]
        if "opus" in s:
            y, stats = opus_round_trip(y)
            p.extra.update(stats)
        y = np.asarray(y, np.float64)[warm: warm + n_out]
        if "listener" in s:
            y = listener_dc(y)
        p.extra["clipped"] = float(np.mean(np.abs(y) >= 0.999))
        return y.astype(np.float32), p

    def _noise(self, p: ChannelParams, n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
        if p.noise == "pink":
            return pink_noise(n, rng)
        if p.noise == "hvac":
            return hvac_noise(n, sr, rng)
        pool = self.babble if p.noise == "babble" else self.noise_files
        if p.noise == "babble":
            talkers = [fit(pool[i], n * SR // sr + 1, rng) for i in rng.choice(len(pool), min(4, len(pool)), replace=False)]
            src = np.sum(talkers, axis=0)
        else:
            src = fit(pool[rng.integers(len(pool))], n * SR // sr + 1, rng)
        if sr != SR:
            src = soxr.resample(src, SR, sr)
        src = fit(src, n, rng)
        if p.noise == "babble":  # other people farther away: more reverberant
            h = synthetic_rir(sr, rng.uniform(2.0, 4.0), p.rt60_s, p.room_volume_m3, rng)
            src = signal.fftconvolve(src, h)[:n]
        return src
