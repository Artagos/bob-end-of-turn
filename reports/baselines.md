# Classical baselines vs fixed timers vs pretrained Smart Turn

Code: `turntaking.features` (features), `scripts/train_classical.py` (models), `turntaking.eval` (metrics,
plots), `scripts/run_baselines.sh` (reruns everything below). Each dataset has its own report with every
number: `reports/eval_<source>*.md` + `.png`.

## Setup

- **Features** (`turntaking.features`, about 130 clips/s on 4 cores): computed on the clip up to the decision
  point. They are measured from the end of speech found by an energy VAD and normalised by the clip itself
  (the speaker's turn so far):
  - prosody at the end: final F0 level and slope in semitones relative to the clip median, last voiced F0,
    F0 range (Praat via parselmouth);
  - energy decay and final energy, voicing at the end, unvoiced tail;
  - last voiced stretch, absolute and relative to the speaker's typical stretch (a proxy for final
    lengthening);
  - syllable-rate proxy (energy peaks per second, overall and in the last second relative to overall);
  - speech duration, speech ratio and internal pauses in the window.

  Text features, when `text` is non-empty: word count; whether the last word is a filler, a conjunction, a
  function word or a question word; whether the first word starts a question. No punctuation features (AMI
  text has none, on purpose). **No silence-length feature is used by any model.** `trail_sil_ms` (where the
  clip was cut) is cached only for data checks.
- **Smart Turn trailing silence**: in Smart Turn, complete clips carry more trailing silence (median 484 vs
  224 ms). Classical models on Smart Turn use clips **trimmed to 200 ms of trailing silence**
  (`--trim-silence-ms 200`, the same as Bob's decision point). Trimming doesn't hurt (test AUC lgbm 0.816
  untrimmed → 0.817 trimmed), so the features don't rely on it.
- **Models**:
  - `lr`: median imputation + missing-value indicators, scaling, L2 logistic regression;
  - `rf`: Random Forest, 300 trees;
  - `lgbm`: LightGBM, early stopping on val.

  Each model has a small hyperparameter grid, picked by val AUC. `*_text` = audio + text features.
  `<model>-<source>` = trained on `<source>` and applied here without retraining. `smartturn_v3` is
  pretrained Smart Turn v3.2 (int8, from the Smart Turn workstream), used zero-shot.
- **Splits** come from the manifests. AMI is split by meeting (train 18, val 3, test 3; 12 test speakers).
  Smart Turn has no speaker ids: val is a hash split of upstream train, and test is the upstream test set.
- **AMI next-speaker leak removed** (`--drop-leak`): 440 clips (5.8% of examples, 24% of shifts) where the next
  speaker starts inside the 200 ms decision window are dropped from training, selection and evaluation.
- **Policy** (README): answer at the decision point (200 ms) if p ≥ θ, otherwise at the fallback timer.
  θ is picked **on val** for two operating points, both with a 1500 ms fallback:
  - (a) mean latency no higher than the 700 ms timer's: compare interruptions;
  - (b) interruptions no higher than the 700 ms timer's: compare latency.

  Val and test differ, so the test point lands near the target but not on it. The last column therefore
  gives the latency of the fixed timer that interrupts **as often** as the model did on test (interpolated
  on a 50 ms timer grid). **A model beats a timer only if its latency is below that number.**
- **Pretrained Smart Turn thresholds**: on smartturn, its thresholds are 0.5, not picked on val (our val
  split is in its training data). On AMI they are picked on AMI val like every other model's.
- Brackets show 95% bootstrap intervals over whole speakers (1000 resamples). AMI has only 3 test meetings /
  12 speakers, so the intervals are wide. Smart Turn has no speaker ids, so its intervals resample
  examples and are too narrow.

## AMI headset (close-talk microphone)

| model | AUC (95% CI) | bal. acc | fallback 1500, latency ≤ 700 timer: interruptions | fallback 1500, interruptions ≤ 700 timer: mean latency | timer with those interruptions |
|---|---|---|---|---|---|
| lgbm | 0.731 (0.694–0.771) | 0.676 | 29.3% (24.1%–34.3%) at 722 ms | 651 ms (584–725) at 33.2% | 616 ms |
| rf | 0.745 (0.705–0.790) | 0.684 | 28.6% (23.9%–33.1%) at 697 ms | 644 ms (561–728) at 31.2% | 648 ms |
| lr | 0.731 (0.698–0.768) | 0.678 | 31.4% (25.1%–36.7%) at 640 ms | 626 ms (579–673) at 33.3% | 615 ms |
| lgbm_text | 0.789 (0.745–0.829) | 0.719 | 28.2% (24.2%–31.6%) at 608 ms | 534 ms (443–626) at 35.9% | 571 ms |
| lr_text | 0.793 (0.755–0.830) | 0.718 | 29.0% (24.4%–32.6%) at 580 ms | 516 ms (463–571) at 35.1% | 585 ms |
| smartturn_v3 (zero-shot) | 0.653 (0.624–0.682) | 0.616 | 43.9% (37.3%–50.0%) at 662 ms | 864 ms (730–980) at 33.5% | 611 ms |
| **timer 700 ms** | – | – | 27.7% (23.7%–30.7%) at 700 ms | 700 ms at 27.7% | 700 ms |

![AMI headset](eval_ami_headset.png)

## AMI array (far-field table microphone) and the far-field gap

| model | AUC (95% CI) | bal. acc | fallback 1500, latency ≤ 700 timer: interruptions | fallback 1500, interruptions ≤ 700 timer: mean latency | timer with those interruptions |
|---|---|---|---|---|---|
| lgbm | 0.626 (0.595–0.671) | 0.586 | 40.4% (34.3%–45.6%) at 783 ms | 893 ms (771–998) at 31.8% | 639 ms |
| lgbm-ami_headset | 0.607 (0.573–0.653) | 0.580 | 52.9% (45.4%–58.2%) at 630 ms | 893 ms (819–987) at 37.2% | 549 ms |
| rf | 0.630 (0.595–0.678) | 0.591 | 40.8% (33.4%–46.8%) at 768 ms | 871 ms (748–978) at 32.1% | 633 ms |
| rf-ami_headset | 0.615 (0.582–0.657) | 0.579 | 51.6% (44.5%–56.7%) at 640 ms | 864 ms (773–978) at 37.3% | 548 ms |
| lr | 0.623 (0.590–0.667) | 0.587 | 50.1% (41.4%–56.8%) at 612 ms | 814 ms (732–909) at 37.5% | 547 ms |
| lr-ami_headset | 0.623 (0.588–0.674) | 0.598 | 45.3% (34.9%–53.3%) at 680 ms | 957 ms (866–1036) at 29.2% | 678 ms |
| lgbm_text | 0.789 (0.754–0.828) | 0.721 | 29.6% (24.4%–33.7%) at 569 ms | 459 ms (399–517) at 38.7% | 536 ms |
| lgbm_text-ami_headset | 0.773 (0.735–0.809) | 0.720 | 31.7% (26.6%–35.5%) at 580 ms | 491 ms (437–557) at 37.9% | 543 ms |
| lr_text | 0.801 (0.767–0.837) | 0.731 | 26.6% (21.8%–30.5%) at 569 ms | 470 ms (409–535) at 36.6% | 560 ms |
| lr_text-ami_headset | 0.782 (0.748–0.821) | 0.725 | 27.0% (21.8%–31.2%) at 630 ms | 534 ms (474–598) at 32.0% | 636 ms |
| smartturn_v3 (zero-shot) | 0.614 (0.589–0.647) | 0.598 | 41.4% (35.6%–47.0%) at 850 ms | 1095 ms (995–1176) at 29.3% | 676 ms |
| **timer 700 ms** | – | – | 27.7% (23.7%–30.7%) at 700 ms | 700 ms at 27.7% | 700 ms |

![AMI array](eval_ami_array.png)

(In the plots, `smartturn_v3` is drawn solid even though it is also trained elsewhere.)

**Far-field gap, audio-only AUC:**
- headset: 0.73–0.75;
- array, trained on array: 0.62–0.63;
- array, headset model applied without retraining: 0.61–0.62;
- Smart Turn: 0.653 → 0.614.

Text features don't depend on the microphone (about 0.79 everywhere, since the transcript is the same). With
real ASR on far-field audio they would degrade too.

## Bob channel simulator (`*_bobsim`: each test clip through `turntaking.bob_channel`)

The simulator places the speaker 0.5–2 m away, with RT60 0.3–0.7 s, SNR 5–25 dB and Opus coding. Models
are not retrained. For AMI, θ is picked on the simulated val split. For Smart Turn only test was simulated,
so classical thresholds there are 0.5.

| model | AMI headset clean → Bob-sim (AUC) | Smart Turn test clean → Bob-sim (AUC) |
|---|---|---|
| lgbm | 0.731 → 0.685 (0.652–0.721) | 0.817 → 0.750 |
| rf | 0.745 → 0.711 (0.676–0.747) | 0.808 → 0.740 |
| lr | 0.731 → 0.717 (0.679–0.751) | 0.743 → 0.711 |
| lr_text | 0.793 → 0.788 (0.749–0.827) | – (no text) |
| smartturn_v3 (zero-shot) | 0.653 → 0.614 (0.576–0.654) | 0.978 → 0.907 |

On simulated AMI, no audio-only model beats the timer. At the same interruptions, the timer is faster:

| model | model latency | timer latency, same interruptions |
|---|---|---|
| lgbm | 850 ms | 664 ms |
| rf | 765 ms | 636 ms |
| lr | 715 ms | 642 ms |
| smartturn_v3 | 1056 ms | 693 ms |

`lr_text` still saves about 80 ms (498 vs 579 ms). The simulator costs the classical audio models 0.01–0.07
AUC, less than the real AMI array microphone does (−0.12). Reports: `eval_ami_headset_bobsim*.md`,
`eval_smartturn_bobsim.md`.

## Smart Turn test (31,527 clips, 23 languages; classical models trained on the English+Spanish subset)

No pause lengths are available, so there is no interruption rate. The table reports the share of holds
that would be answered at the decision point (a lower bound on interruptions) at the val-picked
classification threshold, and the mean latency on shifts with the 700 ms fallback.

| model | AUC, all languages (95% CI*) | bal. acc | AUC, English (7820 clips) | holds answered early | mean latency, fallback 700 |
|---|---|---|---|---|---|
| lgbm | 0.817 (0.813–0.822) | 0.741 | 0.865 | 32.6% | 394 ms |
| rf | 0.808 (0.804–0.813) | 0.735 | 0.849 | 34.2% | 389 ms |
| lr | 0.743 (0.738–0.749) | 0.673 | 0.775 | 44.5% | 396 ms |
| smartturn_v3 (pretrained, in-domain) | 0.978 (0.977–0.979) | 0.926 | 0.983 | 9.6% | 345 ms |
| smartturn_v3_fp32 | 0.983 (0.982–0.983) | 0.937 | 0.986 | 7.0% | 346 ms |

\* resampling examples (no speaker ids), so the intervals are optimistic. Reports: `eval_smartturn.md`,
`eval_smartturn_en.md`. Mean latency uses each clip's own `decision_ms` (Smart Turn's real trailing
silence), so it is not comparable with AMI.

![Smart Turn](eval_smartturn.png)

## Bob's case: nobody else takes the floor (`reason != 'floor_taken'`)

81% of AMI shifts are someone else jumping in. This subset keeps all holds, plus only the shifts where the
speaker stopped and nobody took the floor within 3 s (`timeout`/`end`). That leaves 5.3% shifts in test,
95 clips, so the intervals are wide.

| source | lgbm | rf | lr | lgbm_text | lr_text | smartturn_v3 |
|---|---|---|---|---|---|---|
| ami_headset | 0.730 (0.680–0.787) | 0.747 (0.695–0.803) | 0.757 (0.703–0.807) | 0.774 (0.724–0.825) | 0.781 (0.725–0.831) | 0.665 (0.626–0.721) |
| ami_array | 0.732 (0.676–0.779) | 0.745 (0.688–0.791) | 0.741 (0.680–0.791) | 0.784 (0.731–0.834) | 0.801 (0.751–0.850) | 0.619 (0.589–0.654) |
| ami_headset_bobsim (headset models) | 0.708 (0.657–0.767) | 0.719 (0.664–0.785) | 0.722 (0.644–0.787) | 0.767 (0.709–0.826) | 0.764 (0.693–0.823) | 0.616 (0.582–0.657) |

On this subset the far-field gap of the classical models almost disappears. The array audio mostly hurts on
"floor taken" shifts, probably because the table microphone also hears the other people (backchannels,
overlapping talk before the pause), which confuses the energy-based end-of-speech detection. Smart Turn
stays at about 0.62–0.67 here too. Operating points are in `eval_ami_*_no_floor_taken.md`.

## Side notes on leaks

- **AMI next speaker in the clip** (`eval_ami_*_unfiltered.md`, trained and evaluated with the 440 leaky
  clips). Headset AUC is 0.725–0.799 unfiltered vs 0.731–0.793 filtered. Array audio-only is 0.638–0.665
  unfiltered vs 0.623–0.630 filtered. The features barely pick up the leak on headset audio, but gain
  0.02–0.04 AUC on the array microphone, which hears everybody. Neural models on raw audio would probably
  exploit it far more.
- **Smart Turn trailing silence**: trimming every clip to 200 ms changed classical test AUC by ≤ 0.013
  (lgbm 0.816 → 0.817, rf 0.807 → 0.808, lr 0.730 → 0.743).

## Feature importance (LightGBM; permutation = AUC drop on val, 5 repeats; gain share)

| ami_headset | perm. | gain | ami_array | perm. | gain | smartturn (trimmed) | perm. | gain |
|---|---|---|---|---|---|---|---|---|
| speech_dur_s | 0.046 | 23% | f0_final_st | 0.027 | 12% | energy_final_rel | 0.054 | 9% |
| speech_ratio | 0.046 | 21% | voiced_frac_end | 0.024 | 6% | syll_rate_end_ratio | 0.040 | 11% |
| f0_range_st | 0.019 | 7% | f0_range_st | 0.010 | 9% | f0_last_st | 0.037 | 8% |
| energy_final_rel | 0.014 | 10% | speech_dur_s | 0.009 | 5% | speech_dur_s | 0.032 | 8% |
| syll_rate | 0.012 | 16% | speech_ratio | 0.008 | 5% | energy_slope_end | 0.024 | 6% |
| last_seg_ms | 0.009 | 4% | f0_last_st | 0.008 | 8% | f0_range_st | 0.024 | 6% |

With text (`lgbm_text`, AMI), `n_words` dominates: permutation drop 0.14 on headset and 0.23 on array, over
50% of the gain. The audio features add a little on top. Logistic regression agrees with LightGBM:
- AMI headset: speech_ratio, energy_final_rel, f0_range_st, last_seg_ms;
- Smart Turn: energy_final_rel (0.10), syll_rate_end_ratio, syll_rate, voiced_frac_end.

Full tables are in `runs/classical/<source>/importance_*.csv`.

What the features say (univariate AUC on train, shift vs hold):
- **Smart Turn rewards classic end-of-utterance cues.** A completed utterance ends quieter
  (`energy_final_rel` 0.35), less voiced (`voiced_frac_end` 0.33) and lower in pitch (`f0_last_st` 0.44). It
  speeds up at the end (`syll_rate_end_ratio` 0.66). Incomplete clips often stop abruptly, mid-word, at full
  voice.
- **In AMI meetings, turn shape beats end-of-turn prosody.** Short turns end: turns of ≤ 4 words are 51%
  shifts, vs 6–8% for 30-word turns (`n_words` AUC 0.26, i.e. 0.74 inverted). Short reactions ("yeah, I
  think so") are followed by someone else talking. Little speech in the 8 s window (`speech_ratio`) also
  means shift. The final F0 fall is weak (`f0_final_slope` ≈ 0.50) and missing in about 15% of clips (no
  voicing in the last 300 ms).
- **On AMI, final lengthening points towards hold** (`last_seg_ms` AUC 0.42), most likely because of
  lengthened fillers ("uhm…") before thinking pauses. A final "and/but/so" also means hold (12% shifts vs
  19%). A final "um/uh" is uninformative.

## Conclusions

1. **Audio-only classical models don't beat a well-tuned timer on AMI.** They reach AUC 0.73–0.75 on headset
   audio, but at the same interruption rate their latency matches a timer's (lgbm 651 vs 616 ms, rf 644 vs
   648 ms). In the plots, their curves lie on the fixed-timer curve. On far-field or Bob-simulated audio they
   are worse than the timer.
2. **Pretrained Smart Turn is excellent in its own domain but doesn't transfer to meetings.** It reaches AUC
   0.98 on its test set (classical: 0.82) and 0.91 after the Bob channel simulator. On AMI it drops to
   0.65 (headset) / 0.61 (array, Bob-sim), below our small in-domain classical models, and well behind the
   timer operationally (864 ms vs a 611 ms timer at the same interruptions). Smart Turn data is
   single-speaker dictation to an assistant; AMI pauses happen in multi-party discussion. Bob is closer
   to Smart Turn's domain, but only Bob recordings can settle which result applies.
3. **Text helps on AMI.** `lr_text` / `lgbm_text` reach AUC 0.79–0.80 and save **about 40–100 ms per turn**
   against a timer with the same interruption rate (headset 516 vs 585 ms, array 470 vs 560 ms). Bob would
   need a streaming ASR transcript at the decision point.
4. **The policy matters as much as the model.** With the 700 ms fallback, no θ keeps interruptions at the
   timer's 27.7% while answering early: an early answer can only add interruptions. The useful combination
   is a longer fallback (1500 ms) plus early answers. Accepting more interruptions with a 700 ms fallback
   also works: at about 40% interruptions the models reach about 400 ms mean latency, where a timer needs
   about 550 ms.
5. **Far field hurts the acoustic features**: AUC drops by 0.12 on the AMI array and by 0.01–0.07 through the
   Bob simulator. Retraining on array audio doesn't recover it (0.626 vs 0.607). Most of the loss is on
   "someone else took the floor" shifts, which matter less for Bob.
6. **The uncertainty is large.** AMI has 3 test meetings / 12 speakers, and most model-vs-model differences
   are inside the bootstrap intervals. θ picked on val drifts on test (target 27.7% interruptions, actual
   31–36%), so θ must be re-tuned on Bob's own recordings.

## Limitations

- The energy VAD for "end of speech" is crude in far-field audio and with crosstalk. F0 features are missing
  when the clip ends unvoiced.
- `speech_dur_s` / `speech_ratio` are measured inside an ≤ 8 s window, so "turn length" saturates at 8 s.
- AMI text comes from manual transcripts, not ASR. `n_words` is capped at about 30 by the manifest builder.
- Smart Turn: the val split is by example hash (no speaker ids), so val-based selection may be optimistic.
  The classical models saw only English and Spanish (test has 23 languages), and its intervals ignore
  speaker clustering.
- Latency on shifts assumes Bob answers exactly at the decision point or the fallback (no ASR/LLM time).
  AMI interruption rates use the real pause lengths of holds.
