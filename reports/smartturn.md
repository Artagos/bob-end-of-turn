# Smart Turn v3.2: dataset and zero-shot baseline

Code: `src/turntaking/data_smartturn.py`, `src/turntaking/models/smartturn.py`, `scripts/build_smartturn.py`,
`scripts/predict_smartturn.py`, `scripts/report_smartturn.py` (all tables below); tests: `tests/test_smartturn.py`.

```
W="systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 taskset -c 0-5"
$W uv run python scripts/build_smartturn.py download-test                                # 4.8 GB
$W uv run python scripts/build_smartturn.py download-train --languages eng,spa --max-gb 6.5
$W uv run python scripts/build_smartturn.py convert --workers 6     # clips + manifest + smartturn.done
$W uv run python scripts/predict_smartturn.py --manifest data/manifests/smartturn.parquet   # -> data/preds/smartturn_v3__smartturn.parquet
$W uv run python scripts/predict_smartturn.py --manifest data/manifests/smartturn.parquet --variant gpu --split val --split test
$W uv run python scripts/predict_smartturn.py --manifest data/manifests/smartturn.parquet --split val --split test --trim-silence-ms 200
$W uv run python scripts/predict_smartturn.py --manifest data/manifests/smartturn.parquet --split test --bench 300 --workers 6
uv run python scripts/report_smartturn.py --preds data/preds/smartturn_v3__smartturn.parquet
```

Downloads use plain HTTPS with resume (`http_download`). The hub's Xet client stalled on this network.

## 1. Dataset

| | value |
|---|---|
| source | [pipecat-ai/smart-turn-data-v3.2-test](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test) @ `dfc17924`, [-train](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train) @ `f8c95d28` |
| licence | **CC BY 4.0** (attribution: Pipecat, Liva AI, Midcentury, MundoAI). Background noise mixed in is CC0 from freesound (listed in the dataset README) |
| upstream size | test 31,527 clips / 4.84 GB (10 parquet shards); train 270,946 clips / 41.4 GB (83 shards); 23 languages |
| format | FLAC 16 kHz mono 16-bit; `id` (uuid), `language` (ISO 639-3), `endpoint_bool` (complete), `midfiller`, `endfiller`, `synthetic`, `dataset` (sub-corpus), `spoken_text` (**always null**) |
| speaker / session | **none.** No speaker field, no transcript |
| labelling ([guide](https://github.com/pipecat-ai/smart-turn/blob/main/docs/data_generation_contribution_guide.md)) | one turn per clip; "incomplete" ends in a filler, a connective or a "thinking" prosody, never mid-word; clips "should end with ~200 ms of silence" (Smart Turn runs after 200 ms of VAD silence) |
| upstream train/val | `train.py` splits the train set at random (`train_test_split(test_size=0.1, seed=42)`). The test set is separate |

What we downloaded (`data/raw/smartturn/`, 11.5 GB):

| part | content | size |
|---|---|---|
| `hf_test/` | full test set, untouched | 4.84 GB |
| `train_eng-spa/` | train shards 0-39 of 83 (shards are uuid-ordered, so this is a random ~48%), rows filtered to `eng`+`spa`, audio bytes untouched | 6.55 GB |
| `model/` | smart-turn-v3 ONNX files + benchmark reports | 87 MB |
| `vad/silero_vad_v6.onnx` | Silero VAD v6 (MIT), same file as faster-whisper 1.2.1 (the one Bob's `listener.py` runs), used to measure trailing silence | 1.2 MB |
| `smart-turn-repo/` | github.com/pipecat-ai/smart-turn @ `4e12f2bb` (reference only, never executed) | 0.5 MB |

Clips: `data/clips/smartturn/{test,train}/<uuid>.wav`, 6.1 + 7.7 GB.

### Manifest `data/manifests/smartturn.parquet` (70,915 rows; `smartturn.done` touched)

| split | n | shift rate | hours (after 8 s cut) | languages |
|---|---|---|---|---|
| train | 35,385 | 0.494 | 63.9 | en 28,410 · es 6,975 |
| val | 4,003 | 0.492 | 7.2 | en 3,229 · es 774 |
| test | 31,527 | 0.498 | 56.5 | 23 (en 7,820 · es 1,783) |

- `label` = `endpoint_bool` (complete = 1 = shift). `pause_ms` = NaN. `speaker` = `session` = `text` = `""`.
- `language` is ISO 639-1 (`en`, `es`, …). The upstream code is in `language_iso3`.
- Audio: the **last 8 s** (Smart Turn's window). 40% of test clips and 51% of train clips are longer and get cut (median 7.2 s and 8.1 s; max 31 s and 45 s).
- `val` = 10% of our train rows, by an md5 hash of the uuid. **This is a split by example, not by speaker**, because no speaker or session field exists. The many TTS clips share a few voices, so train/val speaker overlap is certain. Whether train and test share speakers is unknown. Checked: no byte-identical clip between train/val and test, and no repeated uuid.
- Extra columns: `dataset`, `synthetic`, `midfiller`, `endfiller`, `hf_split`, `duration_s`, `orig_duration_s`, `trailing_silence_ms`, `trailing_silence_energy_ms`, `silence_method`.

Composition (en+es):

| dataset | kind | test en | test es | train+val en | train+val es |
|---|---|---|---|---|---|
| liva_1 | human | 3,831 | | 14,836 | |
| chirp3_1 | TTS (Google Chirp 3) | 1,471 | 1,287 | 6,352 | 5,828 |
| midcentury_1 | human | 1,044 | | 4,020 | |
| mundo_1 | human | | 496 | | 1,921 |
| human_5 / human_convcollector_1 | human | 402 / 90 | | 1,720 / 336 | |
| rime_2, orpheus_* , chirp3_3_short | TTS | 982 | | 4,375 | |

All human Spanish is `mundo_1`. The rest of the Spanish is TTS. `chirp3_2` (8,428 test clips) has no English or Spanish.

### Trailing silence: `decision_ms`

`decision_ms` is the clip's measured trailing silence, as Bob's listener would count it: the trailing 32 ms frames with Silero v6 P(speech) < 0.5, plus the partial last frame. A peak-relative energy measure (`trailing_silence_energy_ms`, 40 dB) is useless here: background noise is mixed into most clips, its median is 5 ms.

| set | label | p5 | p25 | median | p75 | p95 | mean | % < 200 ms |
|---|---|---|---|---|---|---|---|---|
| test | hold | 0 | 72 | 160 | 224 | 960 | 282 | 67 |
| test | shift | 16 | 136 | 192 | 264 | 960 | 321 | 54 |
| train+val (en/es) | hold | 0 | 32 | 224 | 928 | 1756 | 553 | 47 |
| train+val (en/es) | shift | 8 | 160 | 491 | 928 | 1786 | 610 | 34 |

| dataset | median trailing silence (ms) |
|---|---|
| chirp3_* (TTS) | 160 (p95 ~300) |
| liva_1 | 928 (p95 2,400) |
| rime_2 | ~1,500 |
| human_5 / convcollector | 360 / 286 |
| midcentury_1 / mundo_1 | 29 / 84 (clips cut close to the last word) |

- Most clips end with roughly 200 ms of silence, as the guide asks. Silero's hangover after the last word makes these estimates slightly short. Some corpora differ a lot: liva ~0.9 s, rime ~1.5 s, midcentury ~0 s.
- **Mild label leak**: shifts carry more trailing silence. The silence alone gives AUC 0.59 on test and 0.55 on train. A model trained on these clips can partly learn "long silence = complete". Bob always decides at a fixed point (e.g. 200 ms), so for training, consider cutting every clip to the same silence (`--trim-silence-ms`-style). Clip duration alone carries no label signal (AUC 0.51).

## 2. Model: pretrained Smart Turn v3.2

| | value |
|---|---|
| weights | [pipecat-ai/smart-turn-v3](https://huggingface.co/pipecat-ai/smart-turn-v3) @ `f766f81d`; **BSD 2-Clause** |
| files | `smart-turn-v3.2-cpu.onnx` int8, 8.7 MB (= our `smartturn_v3`); `smart-turn-v3.2-gpu.onnx` fp32, 32 MB (= `smartturn_v3_fp32`) |
| architecture | Whisper-Tiny encoder + linear head, ~8 M params; output = sigmoid P(complete) (the ONNX output is named `logits`) |
| input | 16 kHz mono, **last 8 s**, zero-padded **at the start**, Whisper log-mel `(1, 80, 800)`, `do_normalize=True` |
| preprocessing source | copied from [`inference.py`](https://github.com/pipecat-ai/smart-turn/blob/main/inference.py) + [`audio_utils.py`](https://github.com/pipecat-ai/smart-turn/blob/main/audio_utils.py) (`WhisperFeatureExtractor(chunk_length=8)`, `padding="max_length"`, `max_length=128000`, `truncation=True`); ORT session options as theirs; threshold 0.5 |
| trained on | smart-turn-data-v3.2-train (random 90/10 split), 23 languages |

We score one clip at a time (batch 1). The int8 model quantises activations per batch, so batching changes the scores slightly.

## 3. Zero-shot results

**Reproduction check** (full test set, threshold 0.5) against the published [benchmark reports](https://huggingface.co/pipecat-ai/smart-turn-v3/tree/main/benchmarks):

| model | ours: accuracy | published | ours: en | published en | ours: es | published es |
|---|---|---|---|---|---|---|
| v3.2 int8 (cpu) | **92.60%** | 92.63% | 94.2% | 94.26% | 89.8% | 89.57% |
| v3.2 fp32 (gpu) | **93.71%** | 93.71% | 94.7% | 94.71% | 91.5% | 91.53% |

fp32 matches the published per-language and per-dataset tables exactly (0.00 points everywhere). int8 matches to within 1.0 point (worst: `mundo_1`, 5 of 496 clips). The int8 model quantises activations per batch, and their benchmark ran batches of 2, so small int8 differences are expected. The preprocessing is reproduced.

Our metrics (threshold 0.5):

| model | subset | n | acc | bal. acc | AUC | precision | recall | F1 shift |
|---|---|---|---|---|---|---|---|---|
| smartturn_v3 (int8) | test, all 23 languages | 31,527 | 0.926 | 0.926 | 0.978 | 0.908 | 0.947 | 0.927 |
| smartturn_v3 | test en+es | 9,603 | 0.934 | 0.935 | 0.980 | 0.915 | 0.954 | 0.934 |
| smartturn_v3 | test en | 7,820 | 0.942 | 0.943 | 0.983 | 0.926 | 0.960 | 0.942 |
| smartturn_v3 | test es | 1,783 | 0.898 | 0.899 | 0.961 | 0.872 | 0.929 | 0.899 |
| smartturn_v3_fp32 | test en+es | 9,603 | 0.941 | 0.941 | 0.983 | 0.934 | 0.947 | 0.940 |
| smartturn_v3_fp32 | test es | 1,783 | 0.915 | 0.915 | 0.970 | 0.908 | 0.920 | 0.914 |
| smartturn_v3_trim200 (int8) | test en+es | 9,603 | 0.930 | 0.930 | 0.978 | 0.915 | 0.945 | 0.930 |
| smartturn_v3 | val (**in-sample**) | 4,003 | 0.961 | 0.962 | 0.991 | 0.946 | 0.977 | 0.961 |

Per-language (int8, test; full table from `report_smartturn.py`):

| best | acc | | worst | acc |
|---|---|---|---|---|
| ko | 0.973 | | vi | 0.792 |
| tr | 0.965 | | mr | 0.827 |
| ja | 0.962 | | bn | 0.839 |
| de | 0.961 | | zh | 0.863 |
| en | 0.942 (10th) | | es | 0.898 (5th worst) |

en/es by sub-corpus (int8, test):

| lang | dataset | n | acc | AUC |
|---|---|---|---|---|
| en | liva_1 (human) | 3,831 | 0.938 | 0.983 |
| en | midcentury_1 (human) | 1,044 | 0.983 | 0.998 |
| en | human_5 (human) | 402 | 0.963 | 0.990 |
| en | chirp3_1 (TTS) | 1,471 | 0.925 | 0.966 |
| es | chirp3_1 (TTS) | 1,287 | 0.916 | 0.972 |
| es | **mundo_1 (human)** | 496 | **0.853** | 0.937 |

- **Silence-trim check** (`--trim-silence-ms 200`): we cut every clip's trailing silence to at most 200 ms (Bob's decision point) on the 11,748 test clips that had more. Accuracy is unchanged (0.935 vs 0.935, AUC 0.980 vs 0.981). Mean P(complete) on shifts drops slightly (0.944 → 0.928). The model does not lean on long trailing silence, so scoring at 200 ms is fine.
- `turntaking.eval` runs on these predictions. Operational metrics are empty because `pause_ms` is unknown. **The val split is not held out for this pretrained model**: Pipecat trained on the whole v3.2 train set, so val accuracy is 96%. A threshold chosen on smartturn val (eval picked 0.644) is biased. Use 0.5, or choose on AMI or Bob.

## 4. Inference speed (this laptop: Ryzen AI 9 365, `nice 10`, cores 0-5, batch 1)

| model | ORT threads | features (ms) | ONNX (ms) | total median (ms) | p90 (ms) |
|---|---|---|---|---|---|
| int8 | 1 | 7.4 | 42.1 | 49.7 | 53.1 |
| int8 | 6 | 7.1 | 12.9 | **20.0** | 27.2 |
| fp32 | 1 | 7.2 | 79.9 | 87.3 | 97.6 |
| fp32 | 6 | 7.1 | 19.6 | 26.7 | 27.9 |

Bulk scoring with 6 single-thread workers runs at ~70 ms per clip per core, including WAV reads: 31.5k clips in ~6 min. Pipecat quotes ~12 ms on a fast CPU and ~65 ms on a Pipecat Cloud 1x instance. Set `OMP_NUM_THREADS=1` in multi-process runs: numpy's default threading made it 3.5x slower (the scripts now do this).

## 5. Caveats for Bob

- **Close-mic, clean-ish audio.** Clips are phone/headset-style recordings or TTS with mixed-in noise. Bob has one MEMS mic at desk distance, no NS/AGC, and Opus at ~17 kbps (see `reports/bob_channel.md`). Expect a domain gap: evaluate on `smartturn_bobsim` and on real Bob audio before trusting these numbers.
- **Mostly synthetic.** 81% of test clips are TTS (chirp3, rime, orpheus). Spanish is TTS plus one human corpus (`mundo_1`), and the model is weakest there (85% accuracy). If Bob is used in Spanish, this is the case that matters.
- **Read, assistant-style single utterances**, not conversation. "Incomplete" clips end on fillers or connectives by construction, so the hard cases of real dialogue (lists, hesitations followed by a real end) are rarer than in AMI or Bob.
- **No speaker ids, so no grouped split.** Treat val as optimistic, and treat any model trained on our train split and tested on smartturn test as possibly sharing voices. Smart Turn itself has seen our train/val clips.
- **Trailing silence varies by corpus and correlates with the label** (AUC 0.55-0.59). Normalise it before training.
- **Window**: Smart Turn sees ≤ 8 s ending at the decision point. Bob's turn capture should hand it the whole current turn (not only the last VAD segment), front-padded, per Pipecat's guidance.
- Licences: data CC BY 4.0 (attribution required if redistributed), model and code BSD-2, Silero MIT. All are fine for Bob.
