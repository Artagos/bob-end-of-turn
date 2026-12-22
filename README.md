# End-of-turn prediction for Bob

**Start here.**
- **Final results:** `reports/final_report.pdf` (all numbers on the final data: 34 AMI meetings, 16 test speakers).
- **Extra checks done for the presentation:** `reports/qa_open_questions.md` (random baseline, label types, 2–5 s window, second training run, clustered uncertainty, per-turn interruptions, compute time) and `reports/qa_bob_vad_and_leak_probe.md` (scoring on pauses found by Bob's own voice detector; clip-cut leakage probe). Scripts: `scripts/qa_*.py`.
- **Notebook, whole project:** `notebooks/end_of_turn_full_project.ipynb`: data → labels → timer baseline → classic models → fine-tuning → decision rule and headline → stress tests → words → errors → speed → limits. Every number is computed from the saved results and matches the final report (generator: `scripts/make_notebook_full.py`; re-running needs the `data/` and `runs/` folders, not in this repo).
- **Older notebook:** `notebooks/steps1-3_end_of_turn.ipynb` covers only steps 1–3, on the *first* data release (3 test meetings), so its numbers differ from the final report.
- **Demos:** `demo/README.md` (live microphone demo, offline replay page).
- **Reproducing:** needs the AMI and Smart Turn downloads under `data/` (not in this repo, ~50 GB) and `uv sync`; `scripts/reproduce.sh` reruns the pipeline. Bob's "brain" (the robot software, including shadow mode) is a separate project and not included here.

When someone talking to Bob pauses, has that person finished their turn (Bob should answer now), or are
they only pausing (Bob should keep listening)? Today Bob decides with a fixed timer: 700 ms of silence ends
what you're saying (`listen.end_silence_ms` in `config.yaml`), then a group "gather" window can hold
longer. This project replaces the timer with a model, trained on public data and evaluated on Bob's own
audio.

## The task

An **example** is one **pause**: the moment a speaker stops talking for at least 200 ms (the onset of the
silence). The model may use only the audio **up to the decision point**: the pause onset plus a short
observed silence (`decision_ms`, default 200 ms). Nothing after it.

| label | meaning |
|---|---|
| `shift` (1) | the turn is over: the speaker does not resume within 3 s, or someone else takes the floor |
| `hold` (0) | the same speaker resumes within 3 s, before anyone else speaks |

Smart Turn's `complete` = `shift`, `incomplete` = `hold`.

## Data layout (not in git)

```
data/raw/<source>/          downloads, untouched
data/clips/<source>/        16 kHz mono 16-bit WAV clips, one per example
data/manifests/<source>.parquet
data/preds/<model>__<source>.parquet
runs/                       training outputs, models
reports/                    results (markdown + PNG plots), these are committed
```

## Manifest schema (one row per example, one parquet file per source)

| column | type | meaning |
|---|---|---|
| `id` | str | unique across all sources, `<source>:<anything>` |
| `source` | str | `smartturn`, `ami_array`, `ami_headset`, `bob`, ... |
| `split` | str | `train` / `val` / `test`. **Split by speaker or by session, never by example** |
| `audio_path` | str | path relative to this folder, 16 kHz mono WAV, **ends at the decision point**, at most 8 s long |
| `label` | int | 1 = shift, 0 = hold |
| `pause_ms` | float | for holds: real length of the silence before the speaker resumed. NaN for shifts or unknown (Smart Turn) |
| `decision_ms` | float | silence after the pause onset included at the end of the clip (default 200) |
| `speaker` | str | speaker id (for grouped splits); `""` if unknown |
| `session` | str | meeting / recording id; `""` if unknown |
| `language` | str | ISO code, `""` if unknown |
| `text` | str | transcript of the turn so far if known, else `""` |

Extra columns are allowed. Helpers live in `src/turntaking/manifest.py` (owned by the harness work).

## Predictions schema

`data/preds/<model>__<source>.parquet`: columns `id` (str), `p_shift` (float, 0..1). Every model, including
the fixed-timer baseline, writes this. `turntaking.eval` turns predictions + manifest into metrics.

## Metrics

- Classification: AUC, balanced accuracy, F1 for shift, at the chosen threshold.
- **Operational** (the one that matters for Bob), policy: at the decision point, answer now if
  `p_shift >= θ`; otherwise keep waiting and fall back to the timer (`fallback_ms`, e.g. 700 / 1500).
  - *latency*: mean and median wait before answering on shifts, from the pause onset.
  - *interruption rate*: share of holds where Bob would have answered before the speaker resumed
    (answered at `decision_ms` while `pause_ms > decision_ms`, or the fallback fired with
    `pause_ms > fallback_ms`).
  - Report the latency-vs-interruptions curve over θ, with the fixed-timer baselines as points.

## Ground rules for anyone working here

- **Resources**: the laptop is shared (20 cores, 29 GB RAM, RTX 5070 8 GB). Run heavy Python as
  `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 taskset -c <your cores> uv run ...`.
  Stream big datasets; never load a whole corpus into memory.
- **Disk**: about 110 GB free. Keep `data/raw` under 25 GB total.
- **Dependencies**: `uv add` only under a lock: `flock /tmp/turntaking-uv.lock uv add <pkg>`.
- **Git**: don't commit; the coordinator commits. Never commit `data/` or `runs/`.
- Keep each piece in its own module; don't edit modules another workstream owns.

## Rebuilding everything

`scripts/reproduce.sh` runs the whole AMI pipeline in order, from download to the error analysis; each step
reuses what is already on disk (clips, features, transcripts, trained runs), so adding meetings later only
does the new part. GPU needed for fine-tuning and speech-to-text. The Smart Turn one-off preparation is
listed at the top of the script.

| step | script | output |
|---|---|---|
| 1 data | `download_ami.py`, `build_ami.py`, `simulate_bob.py --extend`, `analyze_ami.py` | `data/manifests/ami_*`, `reports/ami.md` |
| 2–3 timer + classic models | `run_baselines.sh` (`train_classical.py`, `turntaking.eval`) | `reports/eval_ami_*.md` |
| 4 fine-tuned Smart Turn | `run_finetune.sh`, `finetune_smartturn.py predict`, `report_finetune.py` | `runs/smartturn_ft/summary_*.csv` |
| 5 sound + words | `run_asr_gpu.sh` (`run_asr.py --device cuda`), `run_fusion.sh`, `fallback_tuning.py` | `reports/eval_fusion_*.md`, `runs/fusion/timing_*`, `runs/fusion/fallback_*` |
| 6 Bob's audio | `replay_capture.py` (dry run on AMI; real Bob data needs consent) | `reports/replay_capture.md` |
| 7 errors | `error_analysis.py`, `label_audit.py` (listening check of the labels) | `runs/analysis/` |

Splits (`turntaking.data_ami`): train = 6 meetings of the AMI training speaker groups; val and test come
from the AMI dev and eval groups, so no speaker crosses splits. `AMI_MEETINGS_EXTRA_EVAL` lists 22 more
val/test meetings of the same groups; they are used as soon as their audio is downloaded (the AMI mirror
was answering 503 on 2026-12-20).

Speech-to-text: every clip is transcribed with Bob's model and decoding options on the GPU
(`--device cuda`, int8_float16). On 300 clips this differs from Bob's CPU int8 on 2.8% of words with the
same WER against the manual transcript; Bob's timing always comes from a CPU run (`run_asr.py --bench`).
