# Open questions on the headline result

Headline under test: "about 120 ms sooner than a timer that interrupts as often, on a simulated Bob microphone".
That is smartturn_ft_main_s0, test set, Bob-sim. θ 0.5254 and fallback 950 ms were picked on val. Mean wait 540 ms, 31.3% interrupted, +120 ms (+57 to +193).
I reproduced it exactly before running anything else.

All numbers are on test with the drop_leak filter. Test has 10,175 pauses: 2,558 shifts and 7,617 holds, from 16 meetings, 16 speakers and 4 speaker groups.
Scripts: `scripts/qa_common.py`, `qa_analyses.py`, `qa_turns.py`, `qa_smartturn_dups.py`, `qa_smartturn_neardup.py`. Raw outputs are in `runs/qa/` (q1–q8 json/csv/log).
Nothing in data/, src/, reports/ or the existing scripts was changed.

## Overall

**Strengthen the headline**
- Q1: the method doesn't create gains from noise. A random early-answer policy matched to 31.3% interruptions is 163 ms *slower* than the timer. Shuffled scores put through the full protocol fall back to the 700 ms timer every time (saved exactly 0).
- Q2: the gain holds for both main kinds of shift. Floor taken: +119 ms. Timeout: +114 ms.
- Q7: changing the resume window from 3 s to 2–5 s moves the result only between +105 and +131 ms.
- Q8: there is no leakage that matters on Smart Turn's test set, and it doesn't touch the AMI headline anyway.

**Weaken it**
- Q3: the result depends on which speaker group you look at. One of the 4 test groups (EN2002, AMI's non-scenario meetings, not in train or val) is −20 ms. Resampling whole groups widens the interval to +14 to +198.
- Q4: seed 1 gives +93 ms on Bob-sim. The two-seed mean is +107 ms. Seed 0 is the better of the two on every mic.
- Q5: users feel a two-level wait. 55% of finished turns get an answer at 200 ms, but 45% wait 950 ms, which is 290 ms longer than the timer.
  - Counted per turn, the model interrupts 38% of turns. The timer with the same per-pause interruption rate interrupts 32%.
  - Matched on turns interrupted, the seed-0 model is 36 ms *slower* than a 504 ms timer (−65 to −4). Seed 1 is +3 ms (−29 to +38).
- Q6: adding inference time (37 ms median, 69 ms p90) leaves +100 ms or +82 ms.
- Q9: seed 0 was trained, tested and exported before seed 1 existed. But the fallback-tuning protocol was written 5 days later, when both seeds' test AUCs were known (seed 0 was higher on all three mics), and it was only run on seed 0.
  - The protocol first gave +185 ms on Bob-sim with the 3-meeting test set. It fell to +120 ms after 13 more test meetings were added.

**Bottom line.** "About 100 ms sooner per pause" is better supported than "120". That covers both seeds (+107) and the 37 ms of compute (+100 for seed 0). The uncertainty is large: roughly +15 to +200 ms when whole speaker groups are resampled. The gain is per pause and does not carry over to "per turn". There the model is no better than a slightly shorter timer.

---

## 1. Random-model sanity check

**Method.** Policy A answers early at random, at a rate set so that test interruptions equal the model's 31.3%. It uses the same 950 ms fallback and is compared with the timer that interrupts as often (I give the expected value and 1,000 random draws). Policy B shuffles p_shift within val and within test, then runs the full headline protocol (θ and F picked on val). I repeated B 50 times.

| policy | early-answer rate | mean wait | interrupted | same-interruption timer | saved |
|---|---|---|---|---|---|
| model (seed 0) | 54.7% of shifts | 540 ms | 31.3% | 660 ms | **+120 ms** |
| random, same F and same interruptions | 17.0% of all pauses | 823 ms | 31.3% | 660 ms | **−163 ms** (draws: −179 to −147) |
| shuffled p_shift, full protocol (50 shuffles) | none in effect | 700 ms | 28.7% | 700 ms | **0 ms** in all 50 (AUC 0.50; F = 700 every time) |

Timer curve on test: 600 ms → 35.3%, 650 → 32.0%, 700 → 28.7%, 950 → 17.7%.

**Conclusion.** A random policy lands far above the timer curve (−163 ms), and the protocol turns random scores back into the plain 700 ms timer. So the +120 ms comes from the scores, not from the tuning.

## 2. Label slice (kind of shift)

**Method.** I kept all holds and only the shifts of one `reason`, then recomputed test AUC and the headline policy with θ/F fixed. 95% CI from 1,000 speaker resamples.

| shifts kept | shifts | holds | AUC | shifts answered at 200 ms | mean wait | saved |
|---|---|---|---|---|---|---|
| all | 2,558 | 7,617 | 0.770 | 54.7% | 540 | +120 (+57 to +193) |
| floor_taken | 1,974 | 7,617 | 0.772 | 54.6% | 540 | +119 (+51 to +196) |
| timeout (no resume in 3 s) | 559 | 7,617 | 0.759 | 53.8% | 546 | +114 (+65 to +172) |
| end (speaker never speaks again) | 25 | 7,617 | 0.866 | 84% | 320 | +340 (n too small) |

On val, AUC is 0.709 for floor_taken and 0.771 for timeout.

**Conclusion.** The model works about equally for "someone else took the floor" and "the speaker just stopped". It isn't working only for one kind of shift.

## 3. Clustered uncertainty

**Method.** Same θ/F. I resampled whole speakers, whole meetings (session), or whole speaker groups (the first 6 characters of the meeting id) 1,000 times. Saved ms per group and per meeting use that subset's own same-interruption timer.

| resampling unit | clusters | saved 95% CI | wait CI | interruption CI |
|---|---|---|---|---|
| speaker (as published) | 16 | +57 to +193 | 489–583 | 27.9–35.7% |
| meeting | 16 | +58 to +180 | 517–561 | 28.3–34.9% |
| speaker group | 4 | **+14 to +198** | 508–569 | 27.0–37.7% |

| group | pauses | shifts | AUC | wait | interrupted | same-int. timer | saved |
|---|---|---|---|---|---|---|---|
| EN2002 | 2,726 | 823 | 0.686 | 526 | 40.5% | 506 | **−20** |
| ES2004 | 2,161 | 571 | 0.783 | 499 | 31.7% | 655 | +155 |
| IS1009 | 1,814 | 422 | 0.780 | 545 | 26.3% | 664 | +119 |
| TS3003 | 3,474 | 742 | 0.806 | 582 | 27.3% | 792 | +209 |

- Leaving one group out gives +68 to +178 ms.
- 14 of 16 meetings are positive. The two negative ones are EN2002a (−63) and EN2002d (−30); EN2002b and EN2002c are about +3/+4.
- With only 4 groups the percentile bootstrap is rough: there are just 35 distinct resamples.
- EN2002 is the only group with no counterpart in train or val. Train and val are ES/IS/TS scenario meetings only.

**Conclusion.** Resampling meetings barely changes the interval. Resampling speaker groups pushes the lower end down to about +14 ms, and on one of the four groups (EN2002) the model saves nothing.

## 4. Seed variance in the headline

**Method.** I ran the full headline protocol (θ and F picked on val, 1,000 speaker resamples) for seeds 0 and 1 on all three mics.

| mic | seed | θ | F | AUC | wait | interrupted | saved (95% CI) |
|---|---|---|---|---|---|---|---|
| Bob-sim | 0 | 0.525 | 950 | 0.770 | 540 | 31.3% | +120 (+57 to +193) |
| Bob-sim | 1 | 0.488 | 800 | 0.749 | 557 | 32.0% | +93 (+51 to +147) |
| headset | 0 | 0.480 | 950 | 0.791 | 490 | 32.5% | +153 (+97 to +220) |
| headset | 1 | 0.258 | 1000 | 0.772 | 479 | 34.6% | +132 (+68 to +219) |
| table mic | 0 | 0.595 | 800 | 0.740 | 614 | 31.3% | +47 (+17 to +79) |
| table mic | 1 | 0.448 | 950 | 0.719 | 575 | 34.1% | +43 (−16 to +120) |

Two-seed means: **Bob-sim +107 ms**, headset +143 ms, table mic +45 ms. AUC means are 0.759, 0.782 and 0.730.

**Conclusion.** Seed 1 confirms the direction everywhere, but seed 0 is the better seed on all three mics. A fair Bob-sim number is about +107 ms, and the table-mic interval for seed 1 includes zero.

## 5. What users feel

**Method.** I worked out the wait on shifts and where interruptions happen for the seed-0 Bob-sim policy on test. Per-turn view: a turn is one speaker's consecutive pauses up to and including their shift. Turns were grouped on the full test manifest and scored on the rows the headline keeps. A turn counts as "interrupted" if any of its holds was cut.

Wait on finished turns (2,558 shifts):

| policy | answered at 200 ms | median | p75 | p90 | mean |
|---|---|---|---|---|---|
| model | 54.7% | 200 | 950 | 950 | 540 |
| same-interruption timer | 0% | 660 | 660 | 660 | 660 |
| 700 ms timer | 0% | 700 | 700 | 700 | 700 |

Interruptions (7,617 holds):

| | holds cut | share of holds |
|---|---|---|
| model, cut at 200 ms | 1,325 | 17.4% |
| model, cut at the 950 ms fallback | 1,062 | 13.9% |
| model, total | 2,387 | 31.3% |
| same-interruption timer (660 ms) | 2,426 | 31.8% |
| 700 ms timer | 2,184 | 28.7% |

Of the 1,325 holds cut at 200 ms, 867 had pauses of 660 ms or less, so the matched timer would never have cut them. The median real pause of a hold cut at 200 ms is 470 ms.

Per turn (2,875 turns, 1,570 with at least one scored hold, 3.5 pauses per turn on average):

| | turns with ≥1 interruption | among turns that have a hold |
|---|---|---|
| model seed 0 | **38.4%** | 70.3% |
| same-interruption timer (660 ms) | 31.7% | 58.0% |
| 700 ms timer | 29.7% | 54.5% |
| timer with the model's per-turn share | 504 ms | |

Matched on the share of turns interrupted, the seed-0 model (mean wait 540 ms) is **36 ms slower** than a 504 ms timer (−65 to −4, 300 speaker resamples). For seed 1, the same comparison gives +3 ms (−29 to +38).

**Conclusion.** Per pause the model wins. But almost half of finished turns wait 950 ms, and the model spreads its cuts over more turns than a timer does (timers cut the same long-pausing turns again and again). Counted per turn, it is no faster than a slightly shorter timer.

## 6. Compute time included

**Method.** θ/F fixed. Early answers go out at 200 + compute ms, using 37 ms (median) and 69 ms (p90) for model_int8dyn with 6 threads from `runs/smartturn_ft/latency.csv`. A: interruptions counted as before (the decision is taken at 200 ms). B: a hold whose speaker resumes before the answer goes out is not counted (optimistic). The timer needs no inference.

| compute | early answer at | mean wait | interrupted (A) | saved (A, 95% CI) | interrupted (B) | saved (B) |
|---|---|---|---|---|---|---|
| 0 ms | 200 ms | 540 | 31.3% | +120 | 31.3% | +120 |
| 37 ms (median) | 237 ms | 560 | 31.3% | **+100** (+35 to +172) | 29.3% | +131 |
| 69 ms (p90) | 269 ms | 577 | 31.3% | **+82** (+18 to +154) | 28.0% | +135 |

**Conclusion.** With inference time counted honestly (A), about 100 ms is left at the median compute time and about 80 ms at p90.

## 7. The resume window

**Method.** The manifest has `gap_ms` (resume − onset whatever the label) and `next_other_ms`, so the labels can be redone without new audio.
- 2 s and 2.5 s are exact: holds with gap_ms above the window become shifts.
- 4 s and 5 s are an approximation: timeouts whose speaker resumes within the window, and where no other non-backchannel speech started at least 100 ms before the resume, become holds with pause_ms = gap_ms.

I report both θ/F fixed and θ/F re-picked on the relabelled val. They came out identical: 0.525 and 950 ms in every case.

| window | test labels changed | test shifts / holds | AUC | wait | interrupted | saved (95% CI) |
|---|---|---|---|---|---|---|
| 2.0 s | 255 holds → shifts | 2,813 / 7,362 | 0.761 | 554 | 29.0% | +105 (+47 to +173) |
| 2.5 s | 83 → shifts | 2,641 / 7,534 | 0.768 | 544 | 30.6% | +115 (+53 to +188) |
| 3.0 s (published) | – | 2,558 / 7,617 | 0.770 | 540 | 31.3% | +120 (+57 to +193) |
| 4.0 s (approx.) | 119 timeouts → holds | 2,439 / 7,736 | 0.777 | 531 | 32.4% | +129 (+63 to +203) |
| 5.0 s (approx.) | 165 → holds | 2,393 / 7,782 | 0.777 | 529 | 32.8% | +131 (+65 to +205) |

**Conclusion.** The result moves by only about 15 ms either way between a 2 s and a 5 s window. A stricter (shorter) window costs a little, but the 3 s choice isn't what makes the result.

## 8. Smart Turn's own test set: train/test overlap

**What can be checked.**
- There is no text: the upstream `spoken_text` is null and the manifest `text` is empty. So transcript overlap can't be tested.
- The local train side only has the English and Spanish upstream train shards (39,388 clips). So only the en/es part of the test set can be compared: 9,603 of 31,527 clips (30%).
- The pretrained Smart Turn v3.2 was trained on the full multilingual upstream train, which is not on disk.

**Method.**
- Exact: SHA-1 of the full 16-bit PCM of all 70,915 converted clips, and of the last 1 s of speech before the trailing silence. Clip-id overlap too.
- Near-duplicates: each en/es test clip's nearest train or val clip by the 50 ms energy envelope of its last 4 s. Candidates (similarity > 0.97, 502 of them) were checked by waveform correlation.

| check | result |
|---|---|
| shared clip ids | 0 |
| identical full audio (train vs test) | 0 |
| identical last 1 s of speech | 0 |
| near-identical audio (waveform corr > 0.9; all were > 0.99) | **25 test clips (0.26% of en/es test)**, all from dataset `liva_1`, labels agree 25/25 |
| of those, in the 8,000-clip subset used to evaluate the fine-tuned models | 10 |
| matching train clips that were in main_s0's training ids | 4 |

**Conclusion.** There are no exact duplicates. There are a few re-encoded copies (25 in the en/es test set, 10 in the 8,000-clip evaluation subset), which is too few to move an AUC.
- This is a lower bound: the search only catches end-aligned copies, and the same sentence in another voice can't be detected without text.
- The other 70% of the test set (other languages) can't be checked locally.
- None of this affects the AMI headline.

## 9. Provenance of choices (facts from git, logs and file times)

Seed 0 as "main":
- On 2026-12-15, main_s0 was trained 11:57–12:30 and its predictions were written by 12:56. `predict_main_s0.log` prints test AUCs on the 3-meeting test: table 0.776, headset 0.831, Bob-sim 0.807.
- main_s0 was exported to int8 at 13:05.
- main_s1 was trained 13:46–14:19 and its ONNX written at 14:39. `run_all.log` shows test AUCs 0.761, 0.809 and 0.795, all below seed 0.
- In `run_finetune.sh` (first committed in 80e85dd, 2026-12-15 15:19) the run order puts main_s0 first and main_s1 sixth.
- So seed 0 was the first run and was exported before seed 1 existed. Its own test AUCs did exist when it was exported.

Fallback tuning:
- `scripts/fallback_tuning.py` has mtime 2026-12-20 18:31 and first appears in commit cf6ba4d (2026-12-20 18:36). That is 5 days after the phase-2 results (80e85dd, 2026-12-15).
- Its docstring says it was written after the phase-2 cascade showed gains, to test whether the gain came from the shorter fallback.
- Its `MODELS` list contains only `smartturn_ft_main_s0` among the fine-tunes. Seed 1 was never run through it until this check.
- Its first results, on 3 val and 3 test meetings (archived in `data/preds_archive/before_extra_meetings_2026-12-20/fusion/`), were Bob-sim +185 ms (F 900), headset +220, table +114.
- After the 22 extra dev/eval meetings were added (outputs 2026-12-20 22:21–22:22; commit 0b44b0c, 23:00), the numbers became +120 (F 950), +153 and +47.
- The final report says this ("saved 114/185/220 → 47/120/153 ms").

Why train is the smallest split:
- `data_ami.py` says the released manifests were built from the 12 meetings whose audio was downloaded before the AMI mirror started returning 503 on 2026-12-10.
- `AMI_MEETINGS_PLANNED_EXTRA` lists 12 more training meetings that were never added.
- When the mirror came back on 2026-12-20, only meetings from the existing dev/eval speaker groups were added, "so val/test grow without new speakers crossing into train; train (and every model trained on it) is unchanged".
- Result: train is 6 meetings, 24 speakers, 4,075 pauses. Val is 12 meetings and 6,333 pauses; test is 16 meetings and 10,992 pauses (before the leak filter).

**Conclusion.** Seed 0 being "main" came before seed 1 existed. But the headline protocol was designed and run only on seed 0 after both seeds' test numbers were known, and its first, larger result came from a 3-meeting test set. The small training split is the result of a download outage, not of a choice made from results.
