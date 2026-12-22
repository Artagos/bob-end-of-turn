# QA: does the ~120 ms Bob-sim advantage survive Bob's own pause detection? Is the model reading the clip cut?

Independent check of the headline: fine-tuned Smart Turn (`smartturn_ft_main_s0`) on Bob-sim answers ~120 ms
sooner than a timer that interrupts as often. Nothing existing was modified or retrained. New code is in
`scripts/qa_bob_vad_*.py` and `scripts/qa_leak_probe.py`. Outputs are in `runs/qa/bob_vad/`. Clips are in
`data/qa/bob_vad/` (3.7 GB, safe to delete).

## Short answer

- **Concern A (perfect pause timings): the advantage shrinks but survives.** On pauses found by Bob's own
  Listener (Silero VAD, repo `config.yaml`), on all 16 test meetings, the fine-tuned model saves **+95 ms
  (95% CI +65 to +125)** with the report's θ = 0.5254 / F = 950 ms. With θ/F re-picked on validation
  Bob-detected pauses it saves **+114 ms (+92 to +142)**. Scored against AMI's labels on the Bob-found pauses
  that match an AMI pause, it saves +83 ms (+38 to +120). The headline set gives +119 ms on the same
  meetings. All intervals exclude zero.
- **AUC drops from 0.77 to about 0.73 on Bob-detected pauses.** The cause is *which* pauses Bob's VAD finds,
  not *where* it cuts them. On the same pauses, cutting at Bob's onset or at the reference onset gives the
  same AUC (0.735 vs 0.738; Spearman of scores 0.986). The pauses Bob finds are harder: on the reference
  cut they score 0.738, against 0.780 for all pauses.
- **Concern B (clip-cut leakage): no sign that the model relies on it.** On the same audio, moving the cut
  from onset + 100 ms to onset + 300 ms leaves AUC flat (0.778 to 0.781). Scores barely move (mean p changes
  by ≤ 0.012; Spearman between cuts ≥ 0.97). A model that measured the silence would react to 200 ms of
  extra silence. A weak link to the dropped `trail_sil_ms` feature does remain (within-class Spearman −0.12
  to −0.37). Removing it costs at most 0.02 AUC, so it is not where the model's skill comes from.

## What was run

The replay harness (`scripts/replay_capture.py` + `src/turntaking/replay.py`) plays a whole AMI headset
recording through the Bob channel simulator (one draw per person for the whole meeting). The audio then goes
into the brain's real `Listener` + `TurnCapture` (brain venv, repo `config.yaml`: vad_threshold 0.5,
end_silence 700 ms, decision 200 ms). The other participants play Bob (half duplex). TurnCapture writes
each clip exactly as Bob would: the 8 s up to **Bob-VAD onset + 200 ms**. It labels each clip by Bob's
rule: hold if the speech resumes within 3 s before "Bob" talks. It also records Bob's own measured
`pause_ms`. The original run covered only 3 test meetings and deleted the clips; this run covered all
16 test meetings and all 12 validation meetings (val was used to pick θ/F) and kept the clips.

Commands (from `ml/turn-taking`):

```bash
W="systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 nice -n 10"
# 1. replays (28 meetings x 3-5 people, 3 processes, ~35 min wall)
$W bash -c 'uv run --no-sync python scripts/qa_bob_vad_replay.py --meetings EN2002a,EN2002b,EN2002c,EN2002d,ES2004a,ES2004b,ES2004c,ES2004d,ES2011a,ES2011b > runs/qa/bob_vad/replay_1.log 2>&1 &
  uv run --no-sync python scripts/qa_bob_vad_replay.py --meetings IS1009a,IS1009b,IS1009c,IS1009d,ES2011c,ES2011d,IS1008a,IS1008b,IS1008c > runs/qa/bob_vad/replay_2.log 2>&1 &
  uv run --no-sync python scripts/qa_bob_vad_replay.py --meetings TS3003a,TS3003b,TS3003c,TS3003d,IS1008d,TS3004a,TS3004b,TS3004c,TS3004d > runs/qa/bob_vad/replay_3.log 2>&1 & wait'
# 2. scoring: runs/smartturn_ft/main_s0/model_fp32.onnx, onnxruntime CPU, batch 1, Smart Turn's 8 s window
$W uv run --no-sync python scripts/qa_bob_vad_score.py std --workers 6      # headline clips (Bob-sim + headset, val+test), 5 min each
$W uv run --no-sync python scripts/qa_bob_vad_score.py bobvad --workers 6   # 15,213 Bob-VAD clips, 4.5 min
$W uv run --no-sync python scripts/qa_bob_vad_score.py refcut --split test --workers 6  # same streams, reference cuts, ~27 min
# 3. analysis
uv run --no-sync python scripts/qa_leak_probe.py        # -> leak_probe.md
uv run --no-sync python scripts/qa_bob_vad_analyze.py   # -> analysis.md / analysis.json (~2 min, 1000 speaker resamples)
```

Model used for scoring: **fp32 ONNX** (`model_fp32.onnx`), not the deployed int8dyn. It matches the report's
torch/bf16 predictions on the 16,077 standard Bob-sim val+test clips (Pearson 0.99996, max |Δp| 0.02), and
it reproduces the headline (+119 ms vs the report's +120).

`refcut` regenerates each replayed Bob-sim stream (the channel is seeded by `meeting:person`), applies the
listener's processing (PCM16, per-32 ms-frame DC removal) and cuts at the AMI reference onset + 100/150/
200/250/300 ms. On 183 spot checks the regenerated audio matched the clips Bob's capture wrote exactly
(max |diff| = 0), so row E below holds the same audio as row C with only the cut point changed.

Operating-point procedure: the same as `scripts/fallback_tuning.py` and `turntaking.eval.metrics`. θ gives
the 700 ms timer's validation interruption rate. F is the value on the 700–1500 ms grid with the lowest
validation mean wait. "Saved" is the mean wait of the timer that interrupts as often on test, minus the
model's. 95% CIs come from 1000 resamples of test speakers (16 people).

## Numbers

Detection (Bob's VAD on the replayed Bob-sim audio):

| split | meetings | Bob-VAD pauses | Bob-label shift % | within ±100 ms of an AMI pause | of those, AMI-eligible | AMI reference pauses (eligible) |
|---|---|---|---|---|---|---|
| val | 12 | 5,793 | 26.8 | 47.4% | 2,739 | 5,902 |
| test | 16 | 9,420 | 22.4 | 49.4% | 4,635 | 10,175 |

Bob's VAD finds 4,635 of the 10,175 reference test pauses (46%). Of the pauses it reports, 30% fall where
AMI says the person is still talking (VAD dropouts), and 20% are 100–300 ms off an AMI onset.

Operating points on test (fine-tuned Smart Turn, decision at 200 ms):

| set | θ / F | pauses | AUC | 700 ms timer interrupts | model mean wait | model interrupts | saved vs same-interruption timer |
|---|---|---|---|---|---|---|---|
| A. headline clips: reference onset + 200, AMI labels | 0.525 / 950 (report) | 10,175 | 0.770 (0.736–0.805) | 28.7% | 538 ms | 31.5% | **+119 (+55 to +192)** |
| B. **all Bob-VAD pauses**, Bob's clip, Bob's labels and lengths | 0.525 / 950 (report) | 9,420 | 0.732 (0.714–0.751) | 37.1% (30.7–42.2) | 661 ms | 32.5% | **+95 (+65 to +125)** |
| B. same | 0.510 / 800 (picked on val Bob-VAD pauses) | 9,420 | 0.732 | 37.1% | 553 ms | 39.0% | **+114 (+92 to +142)** |
| C. Bob-VAD pauses matched to AMI, Bob's clip, AMI labels and lengths | 0.525 / 950 (report) | 4,635 | 0.735 (0.702–0.765) | 32.4% | 678 ms | 28.7% | +83 (+38 to +120) |
| C. same | 0.371 / 900 (picked on val matched) | 4,635 | 0.735 | 32.4% | 516 ms | 39.2% | +91 (+43 to +142) |
| D. all eligible pauses, replayed stream, reference cut | 0.525 / 950 (report) | 10,175 | 0.780 (0.751–0.813) | 28.7% | 517 ms | 31.9% | +134 (+78 to +196) |
| E. C's pauses, replayed stream, reference cut | 0.525 / 950 (report) | 4,635 | 0.738 (0.706–0.769) | 32.4% | 670 ms | 28.7% | +91 (+47 to +126) |

With the report's settings on Bob-detected pauses (B), the model is both faster and less interrupting than
Bob's 700 ms timer: 661 ms vs 700 ms mean wait, 32.5% vs 37.1% interruptions.

Paired AUC on identical pauses (AMI labels, speaker-resampled CI of the difference):

| a | b | pauses | AUC a | AUC b | b − a (95% CI) | Spearman(p_a, p_b) |
|---|---|---|---|---|---|---|
| headline clip (per-clip Bob-sim draw) | replayed stream, reference cut | 10,175 | 0.770 | 0.780 | +0.010 (+0.003 to +0.018) | 0.860 |
| replayed stream, reference cut | **same stream, Bob-VAD cut** | 4,635 | 0.738 | 0.735 | **−0.003 (−0.006 to +0.001)** | 0.986 |
| headline clip | replayed stream, Bob-VAD cut | 4,635 | 0.730 | 0.735 | +0.004 (−0.010 to +0.018) | 0.821 |

Leakage probe 1, cut sweep: the same audio cut at different points, on 7,715 test pauses that stay
silent (speaker and others) for at least 300 ms.

| cut after reference onset | AUC | mean p holds | mean p shifts | holds answered at θ=0.525 | shifts answered at θ=0.525 |
|---|---|---|---|---|---|
| 100 ms | 0.778 | 0.269 | 0.522 | 17.9% | 56.5% |
| 150 ms | 0.780 | 0.268 | 0.525 | 17.9% | 57.0% |
| 200 ms | 0.780 | 0.269 | 0.527 | 18.1% | 57.0% |
| 250 ms | 0.781 | 0.267 | 0.524 | 17.6% | 56.4% |
| 300 ms | 0.780 | 0.262 | 0.515 | 16.7% | 54.8% |

Spearman of per-pause scores: 100 vs 200 ms 0.982, 200 vs 300 ms 0.983, 100 vs 300 ms 0.969.

Leakage probe 2, the report's own predictions against the dropped `trail_sil_ms` feature (AMI test, leak
filter, 10,175 pauses):

| | headset | Bob-sim |
|---|---|---|
| AUC of trail_sil_ms alone (shifts have less) | 0.316 (i.e. 0.68 reversed) | 0.395 (0.61 reversed) |
| AUC of p_shift | 0.791 | 0.770 |
| AUC of p_shift with the linear trail_sil part removed | 0.770 | 0.764 |
| AUC of p_shift + trail_sil (LR fit on val) | 0.805 | 0.772 |
| Spearman(p, trail_sil) within holds / within shifts | −0.15 / −0.37 | −0.12 / −0.35 |
| AUC of p within trail_sil quartiles | 0.74–0.78 | 0.72–0.78 |

## Conclusions

- **The ~120 ms advantage mostly survives Bob's own pause detection.** On Bob-detected pauses it is about
  +95 ms with the report's settings and +114 ms with settings re-tuned on Bob-detected validation pauses.
  Against AMI's labels on matched pauses it is +83 to +91 ms. No interval includes zero.
- **The shrinkage comes from which pauses Bob's VAD finds.** Its pauses are harder: more VAD dropouts and
  fewer clear turn ends (on test it finds 34% of shifts vs 49% of holds). Where it cuts makes no difference.
- **The fallback setting matters.** The report's θ/F, carried over unchanged, gives a 95 ms saving. Re-tuned
  on Bob-detected pauses, F drops to 800 ms and the saving rises to 114 ms. On real Bob data, θ and F
  should be tuned on Bob's own pauses.
- **The timer is worse on Bob's pauses than the report says.** It interrupts 37% of the pauses Bob's VAD
  finds, not 28.7% (the earlier 3-meeting replay said 40–44%). The model's absolute interruption rate goes
  up too (32–39%). "Same interruptions as the timer" is a higher bar in absolute terms than the headline.
- **No sign of clip-cut leakage.** Moving the cut by ±100 ms of pure silence leaves scores and AUC
  essentially unchanged. Cutting at Bob's own onset instead of the reference onset changes nothing.
  The model listens to the speech, not to the length of the silence.
- **There is a weak residual link to the dropped trailing-silence feature.** Since adding silence doesn't
  move the scores, the link probably reflects how speech ends (soft fade-outs, breaths, noise that the
  crude energy VAD counts as speech), not where the clip is cut. Taking it out costs ≤ 0.02 AUC.
- A side effect worth knowing: the model hardly uses extra silence (p at 300 ms ≈ p at 100 ms). Deciding
  later, at the same θ, would not make it more confident.

## What remains untested

- **Real Bob audio and real Bob conversations.** Everything here is AMI meetings through a simulated channel.
  "Bob" is the other meeting participants, and the conversation dynamics are four-person meetings, not one
  person talking to a robot.
- **The deployed int8dyn model.** Only fp32 ONNX was scored here.
- **Table mic and plain headset.** Only the Bob-sim (`headset_sim`) replay was redone with the fine-tuned
  model. The table-mic (array) and plain-headset Bob-VAD replays were not, so the +47 ms (table mic) and
  +153 ms (headset) claims are untested on Bob-detected pauses.
- **Latency from the true end of speech.** Latency counts from Bob's own onset, which comes about 32 ms after
  AMI's on matched pauses (from the earlier replay). That delay hits the timer and the model equally, so the
  comparison holds, but absolute waits are slightly understated.
- **Statistical power.** Only 16 test people (12 for validation), so the intervals are speaker-limited. θ/F
  for row B were picked on 12 validation people.
- **Label quality.** Bob's labels use the same "resume within 3 s" rule. The listening audit of label
  quality is still pending in the main report.
- **The silence-trim fix for AMI.** No "trim200"-style retraining for AMI was done. The probes above suggest
  it isn't needed, but that is indirect evidence, not a retrained comparison.

## Appendix: analysis tables
# QA: fine-tuned Smart Turn on pauses found by Bob's own VAD (analysis tables)

fp32 ONNX vs the report's torch/bf16 predictions on the standard Bob-sim clips: {'clips': 16077, 'max |Δp|': 0.020433038473129272, 'pearson': 0.9999623148340013}

## Detection

| split | meetings | speakers | Bob-VAD pauses | recorder shift % | matched to an AMI pause ±100 ms % | matched + AMI-eligible | std (reference) pauses in the same meetings |
|---|---|---|---|---|---|---|---|
| val | 12 | 12 | 5793 | 26.8 | 47.4 | 2739 | 5902 |
| test | 16 | 16 | 9420 | 22.4 | 49.4 | 4635 | 10175 |

By kind (matched = an AMI onset within ±100 ms; early/late = 100-300 ms away; in_speech = AMI says the person is still talking; in_silence = AMI hears nobody):

| Bob-VAD pause kind (test) | n | recorder shift % | AUC vs recorder label | mean p |
|---|---|---|---|---|
| early | 895 | 33.631 | 0.746 | 0.296 |
| in_silence | 91 | 65.934 | 0.437 | 0.603 |
| in_speech | 2828 | 12.659 | 0.730 | 0.287 |
| late | 954 | 24.319 | 0.756 | 0.278 |
| matched | 4652 | 24.893 | 0.738 | 0.261 |

## Operating points (test; 95% CIs from 1000 speaker resamples)

| set | θ / F from | θ | F ms | pauses | shift % | speakers | AUC | 700 ms timer interrupts | model mean wait ms | model interrupts | saved vs same-interruption timer ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A. standard Bob-sim clips, reference onset (headline set), AMI labels | report (fixed) | 0.525 | 950 | 10175 | 25.1 | 16 | 0.770 (0.736 to 0.805) | 28.7% (25.7% to 32.1%) | 538 (488 to 582) | 31.5% (28.0% to 35.9%) | +119 (+55 to +192) |
| A. standard Bob-sim clips, reference onset (headline set), AMI labels | val, re-picked | 0.527 | 950 | 10175 | 25.1 | 16 | 0.770 (0.736 to 0.805) | 28.7% (25.7% to 32.1%) | 540 (489 to 583) | 31.3% (27.9% to 35.7%) | +120 (+56 to +193) |
| B. Bob-VAD pauses (all), Bob-VAD cut, recorder labels + lengths | report (fixed) | 0.525 | 950 | 9420 | 22.4 | 16 | 0.732 (0.714 to 0.751) | 37.1% (30.7% to 42.2%) | 661 (609 to 708) | 32.5% (28.8% to 35.8%) | +95 (+65 to +125) |
| B. Bob-VAD pauses (all), Bob-VAD cut, recorder labels + lengths | val Bob-VAD pauses | 0.510 | 800 | 9420 | 22.4 | 16 | 0.732 (0.714 to 0.751) | 37.1% (30.7% to 42.2%) | 553 (511 to 592) | 39.0% (34.7% to 42.7%) | +114 (+92 to +142) |
| C. Bob-VAD pauses matched to AMI, Bob-VAD cut, AMI labels + lengths | report (fixed) | 0.525 | 950 | 4635 | 18.9 | 16 | 0.735 (0.702 to 0.765) | 32.4% (28.2% to 36.3%) | 678 (630 to 723) | 28.7% (26.1% to 31.1%) | +83 (+38 to +120) |
| C. Bob-VAD pauses matched to AMI, Bob-VAD cut, AMI labels + lengths | val matched pauses | 0.371 | 900 | 4635 | 18.9 | 16 | 0.735 (0.702 to 0.765) | 32.4% (28.2% to 36.3%) | 516 (465 to 570) | 39.2% (34.7% to 43.9%) | +91 (+43 to +142) |
| D. all AMI-eligible pauses, replayed stream cut at reference onset + 200, AMI labels | report (fixed) | 0.525 | 950 | 10175 | 25.1 | 16 | 0.780 (0.751 to 0.813) | 28.7% (25.5% to 31.8%) | 517 (468 to 559) | 31.9% (28.5% to 36.0%) | +134 (+78 to +196) |
| E. = C's pauses, replayed stream cut at reference onset + 200, AMI labels | report (fixed) | 0.525 | 950 | 4635 | 18.9 | 16 | 0.738 (0.706 to 0.769) | 32.4% (28.2% to 36.3%) | 670 (625 to 715) | 28.7% (26.2% to 31.1%) | +91 (+47 to +126) |

## Paired AUC on the same pauses (AMI labels; Bob-found ∩ eligible for rows 2-3)

| a | b | pauses | AUC a | AUC b | b - a | lo | hi | spearman(p_a, p_b) |
|---|---|---|---|---|---|---|---|---|
| standard clip (ref cut, per-clip Bob-sim draw) | replayed stream, ref cut | 10175 | 0.770 | 0.780 | 0.010 | 0.003 | 0.018 | 0.860 |
| replayed stream, ref cut | replayed stream, Bob-VAD cut (Bob's clip) | 4635 | 0.738 | 0.735 | -0.003 | -0.006 | 0.001 | 0.986 |
| standard clip (ref cut) | replayed stream, Bob-VAD cut (Bob's clip) | 4635 | 0.730 | 0.735 | 0.004 | -0.010 | 0.018 | 0.821 |

## Cut-point sweep on the replayed stream (test pauses silent for ≥ 300 ms; same pauses at every cut)

| cut (ms after reference onset) | pauses | AUC | mean p holds | mean p shifts | share answered at θ=0.525, holds | share answered at θ=0.525, shifts |
|---|---|---|---|---|---|---|
| 100 | 7715 | 0.778 | 0.269 | 0.522 | 0.179 | 0.565 |
| 150 | 7715 | 0.780 | 0.268 | 0.525 | 0.179 | 0.570 |
| 200 | 7715 | 0.780 | 0.269 | 0.527 | 0.181 | 0.570 |
| 250 | 7715 | 0.781 | 0.267 | 0.524 | 0.176 | 0.564 |
| 300 | 7715 | 0.780 | 0.262 | 0.515 | 0.167 | 0.548 |

Spearman of p across pauses, cut 100 vs 200: 0.982; 200 vs 300: 0.983; 100 vs 300: 0.969

## Trailing-silence probe (report predictions, AMI test, leak filter)

| quantity | ami_headset | ami_headset_bobsim |
|---|---|---|
| test pauses | 10175.000 | 10175.000 |
| shift % | 25.140 | 25.140 |
| AUC trail_sil alone | 0.316 | 0.395 |
| AUC p_shift | 0.791 | 0.770 |
| AUC p_shift + trail_sil (LR fit on val) | 0.805 | 0.772 |
| AUC p_shift residualised on trail_sil | 0.770 | 0.764 |
| spearman(p, trail_sil) holds | -0.152 | -0.122 |
| spearman(p, trail_sil) shifts | -0.371 | -0.353 |
| spearman(p, trail_sil) all | -0.304 | -0.224 |
| trail_sil median ms holds | 217.500 | 197.500 |
| trail_sil median ms shifts | 207.500 | 147.500 |

AUC within trailing-silence quartiles:

| source | trail_sil quartile (ms) | n | shift % | AUC p_shift within quartile | mean p holds | mean p shifts |
|---|---|---|---|---|---|---|
| ami_headset | (17.499, 207.5] | 4405 | 36.504 | 0.782 | 0.296 | 0.588 |
| ami_headset | (207.5, 217.5] | 2417 | 19.818 | 0.762 | 0.204 | 0.427 |
| ami_headset | (217.5, 227.5] | 891 | 15.937 | 0.737 | 0.194 | 0.393 |
| ami_headset | (227.5, 1997.5] | 2462 | 13.363 | 0.741 | 0.198 | 0.386 |
| ami_headset_bobsim | (14.999, 97.5] | 2596 | 35.940 | 0.771 | 0.362 | 0.608 |
| ami_headset_bobsim | (97.5, 187.5] | 2785 | 25.458 | 0.782 | 0.247 | 0.507 |
| ami_headset_bobsim | (187.5, 267.5] | 2379 | 20.807 | 0.744 | 0.237 | 0.435 |
| ami_headset_bobsim | (267.5, 3897.5] | 2415 | 17.433 | 0.716 | 0.258 | 0.411 |
