# Bob channel simulator: what happens to Bob's audio, and how we approximate it

Code: `src/turntaking/bob_channel.py`; CLI: `scripts/simulate_bob.py`; tests: `tests/test_bob_channel.py`.
Purpose: turn clean public clips into "Bob-like" audio to estimate the domain gap before there is much
real Bob data (`turn_capture` in the brain, `data/manifests/bob.parquet`).

```
W="systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 taskset -c 15-19"
$W uv run python scripts/simulate_bob.py --manifest data/manifests/smartturn.parquet \
    --out-source smartturn_bobsim --split test --workers 5
# ablations: --stages room,noise,mic,resample,listener (no opus), fixed conditions: --distance 2 --snr 5
```

Output: `data/clips/<out>/…wav` + `data/manifests/<out>.parquet`, same rows/labels/splits; `id` =
`<out>:<original id>` (ids must be unique across sources and start with the source, `validate` checks
it), `orig_id` keeps the original for joining predictions; `sim_*` columns hold each clip's draw.
Speed: 40 clips of 8 s in ~1 s on 5 cores.

## 1. The real chain (what we found)

"Firmware" = the body firmware tree (M5 StackChan 1.6.2 + xiaozhi + Bob's patches),
`~/esp/src/StackChan-body/firmware/` on this laptop; the repo's `firmware/patches/*.patch` are diffs
against it. Brain = this repo, `src/stackchan_agent/`.

| stage | what happens | source |
|---|---|---|
| mic | 1 analog MEMS mic (MEMSensing MSM381A3729H9BPC) on ES7210 MIC1, in the CoreS3 case. A second mic (MIC2) and the speaker loopback (MIC3, `AEC_P/N`) exist; the voice path uses MIC1 + the reference | `docs/research/sound-localization.md` §1 (schematic) |
| ADC | ES7210 at **24 kHz** (the I2S bus is shared with the speaker amp, so in = out rate); input format "MR" (mic + reference) | `main/hal/board/config.h:8-10` (`AUDIO_INPUT_REFERENCE true`, 24000/24000); `xiaozhi-esp32/main/boards/m5stack/core-s3/cores3_audio_codec.cc:105` (in rate = out rate) |
| analog gain | requested 60 dB, the ES7210 tops out at **37.5 dB**; fixed (no AGC) | `main/hal/board/stackchan.cc:705-706` (`60.0f`); sound-localization.md §1 |
| resample | **24 → 16 kHz** before the AFE, `esp_ae_rate_cvt`, complexity 2, `PERF_TYPE_SPEED` | `xiaozhi-esp32/main/audio/audio_service.cc:5-10, 74-79` |
| AFE | esp-sr AFE, `AFE_TYPE_FD`, `AFE_MODE_LOW_COST`; **`ns_init = false`, `agc_init = false`**; VAD on (WebRTC VADN, `vad_mode 0`); AEC built (`aec_init` = has reference = true, FD low cost, NLP very aggressive) but **enabled only while the wake word runs or with device AEC**: in Listening the wake word is off (`CONFIG_WAKE_WORD_DETECTION_IN_LISTENING` not set) and device AEC is off (`kAecOff`). So while Bob listens, the AFE passes MIC1 through without NS/AGC/AEC | `xiaozhi-esp32/main/audio/engines/afe_audio_engine.cc:143-179, 368-390`; `application.cc:1074-1080, 1345-1360`; `sdkconfig:1134-1138` (`USE_AUDIO_PROCESSOR=y`, no server AEC); `docs/xiaozhi-protocol.md` §1 |
| encode | **Opus 16 kHz mono, 60 ms frames (960 samples), bitrate AUTO, VBR, complexity 0, DTX on, FEC off, application AUDIO** | `xiaozhi-esp32/main/audio/audio_service.h:66-79` (`AS_OPUS_ENC_CONFIG`); hello `audio_params` `{"format":"opus","sample_rate":16000,"channels":1,"frame_duration":60}` (`docs/xiaozhi-protocol.md` §3.3, §4.2; checked in `xiaozhi/hub.py:_on_hello`) |
| transport | WebSocket (TCP), one raw Opus packet per binary message: no loss, only jitter | `docs/xiaozhi-protocol.md` §4.1 |
| decode | `opuslib_next.Decoder(16000, 1)`, every packet incl. tiny DTX ones; an empty packet → 60 ms of zeros | `src/stackchan_agent/xiaozhi/audio.py` (`UplinkDecoder`) |
| brain | `mic_sink` → `Listener.feed`: per 512-sample frame DC removal, Silero VAD, the utterance → STT; turn capture records these same samples | `xiaozhi/hub.py:375-390`, `listener.py` |
| half duplex | while Bob speaks the robot stops sending mic audio (Speaking state) | `docs/xiaozhi-protocol.md` §4.2, §6 (`tts start`: "Mic uplink stops") |

Measured with libopus at those settings (`opus_round_trip`): **~17 kbps while talking** (libopus AUTO =
60·Fs/frame + Fs = 17 000 bps for 16 kHz / 60 ms; VBR goes lower on easy audio), **DTX after ~3 silent
frames** (1-byte packets, a ~17-byte refresh every ~8 frames), **6.5 ms delay** (lookahead 104 samples).
The audio is band-limited to ~7 kHz by Opus at that rate. Note for turn-taking: DTX can start inside the
200 ms decision window, so the "silence" the model sees is the decoder's comfort noise, not the room.

## 2. The simulation (in order)

| stage | implementation | per-clip draw (default) |
|---|---|---|
| warm-up | 0.5 s of silence prepended (noise only after stage 2), cut at the end: Opus and DTX start warm | — |
| `resample` (up) | 16 → 24 kHz, soxr HQ | — |
| `room` | synthetic RIR: direct path at r/343 s, 6 early reflections 2–30 ms after it, Gaussian tail with exp. decay (RT60; above ~3 kHz RT60 × 0.6), scaled so **DRR = (r_c / r)²** with Sabine's critical distance r_c = 0.057·√(V/RT60). Causal (output truncated to the input length) | distance 0.5–2 m, RT60 0.3–0.7 s, V 30–120 m³ (r_c ≈ 0.4–1.1 m) |
| `noise` | added at an SNR against the active-speech level (RMS of 20 ms frames within 35 dB of the loudest): **pink**, **hvac** (brown rumble + 50/100/150 Hz hum + pink), **babble** (4 other clips of the manifest, each reverberated from 2–4 m), or **file** (`--noise-dir`) | SNR 5–25 dB; noise uniform over pink/hvac/babble |
| `mic` | 2nd-order high-pass (MEMS port + small case), +presence peak at 4 kHz (Q 1), level to an active RMS, ADC noise floor (white), clip at full scale, 16-bit | HPF 100–250 Hz, presence 0–4 dB, level −34…−18 dBFS, floor −78 dBFS |
| `resample` (down) | 24 → 16 kHz, soxr **LQ** (stands in for the firmware's fast, low-complexity converter) | — |
| AFE | nothing (pass-through: NS/AGC/AEC off while listening) | — |
| `opus` | real libopus round trip, the firmware's settings above, decoded like the brain | — |
| `listener` | per-512-sample DC removal, as `Listener.feed` | — |

Same length out as in; the clip still ends at the decision point (room/mic filters are causal; Opus
keeps its 6.5 ms delay as in the robot; soxr's linear-phase filters look ahead < 1 ms). Levels are set
per clip (a talker/gain choice, the only use of the whole clip). Deterministic: the draw is seeded by
`(seed, clip id)`.

## 3. Assumptions and unknowns (check against real Bob data)

1. **AFE = pass-through while listening.** Read from the config, not measured; esp-sr is closed source
   and the LOW_COST FD pipeline may still filter (e.g. a high-pass). If real Bob audio shows a hard
   low cut or gating, add it here.
2. **Mic response, level and noise floor are guesses** (no measurement of the CoreS3 mic in its case).
   37.5 dB of analog gain is high: loud speech close to Bob may clip; the draw keeps clipping rare.
3. **Rooms are statistical**, not geometric (no image-source model, no desk reflection directivity);
   good enough for DRR/RT60 effects, not for exact early reflections.
4. **Noise is synthetic** (pink, HVAC-like, babble from the corpus). Better: record Bob's own mic in the
   office with nobody talking to him (`STACKCHAN_RECORD_MIC=/path.pcm`, `xiaozhi/hub.py`), cut it into
   WAVs and pass `--noise-dir`. Caveat: that noise has already been through Opus once, so add it with
   `--stages room,noise,listener` (skip mic/opus) or accept double coding.
5. **The resampler** is approximated by soxr LQ; the esp_ae response is unknown.
6. **Not modelled**: Bob's own motor noise (head moves), his voice leaking in (the mic is off while he
   talks), Wi-Fi jitter (no effect on content), the wake-word "bridge" replay, the robot's distance to a
   group of several talkers.

## 4. How to use it for the domain gap

1. Score a model on `X` and on `X_bobsim` (same ids via `orig_id`): the drop is the simulated gap.
2. `--stages` ablations say which stage costs most (e.g. opus only vs room only).
3. When `bob.parquet` has a few hundred pauses: compare its statistics (active level, noise floor in the
   decision window, spectral tilt, Opus kbps if logged) with `*_bobsim` and re-centre the draws; then
   compare model metrics on `bob` vs `X_bobsim`. If they agree, the simulator can be used for training-
   time augmentation.

Checked on 40 AMI headset clips (real speech): mean 15.5 kbps (16.3 on active frames), DTX frames where
the clip had silence, clipping < 0.004 % of samples, spectrogram shows the room tail, the noise floor
and Opus's ~7 kHz band limit as expected.
