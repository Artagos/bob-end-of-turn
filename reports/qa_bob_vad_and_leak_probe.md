# QA: fine-tuned Smart Turn on pauses found by Bob's own VAD (analysis tables)

fp32 ONNX vs the report's torch/bf16 predictions on the standard Bob-sim clips: {'clips': 16077, 'max |Δp|': 0.020433038473129272, 'pearson': 0.9999623148340013}

## Detection

| split | meetings | speakers | Bob-VAD pauses | recorder shift % | matched to an AMI pause ±100 ms % | matched + AMI-eligible | std (reference) pauses in the same meetings |
|---|---|---|---|---|---|---|---|
| val | 12 | 12 | 5793 | 26.8 | 47.4 | 2739 | 5902 |
| test | 16 | 16 | 9420 | 22.4 | 49.4 | 4635 | 10175 |

## Operating points (test; 95% CIs from 1000 speaker resamples)

| set | θ / F from | θ | F ms | pauses | shift % | speakers | AUC | 700 ms timer interrupts | model mean wait ms | model interrupts | saved vs same-interruption timer ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A. standard Bob-sim clips, reference onset (headline set), AMI labels | report (fixed) | 0.525 | 950 | 10175 | 25.1 | 16 | 0.770 (0.736 to 0.805) | 28.7% (25.7% to 32.1%) | 538 (488 to 582) | 31.5% (28.0% to 35.9%) | +119 (+55 to +192) |
| A. standard Bob-sim clips, reference onset (headline set), AMI labels | val, re-picked | 0.527 | 950 | 10175 | 25.1 | 16 | 0.770 (0.736 to 0.805) | 28.7% (25.7% to 32.1%) | 540 (489 to 583) | 31.3% (27.9% to 35.7%) | +120 (+56 to +193) |
| B. Bob-VAD pauses (all), Bob-VAD cut, recorder labels + lengths | report (fixed) | 0.525 | 950 | 9420 | 22.4 | 16 | 0.732 (0.714 to 0.751) | 37.1% (30.7% to 42.2%) | 661 (609 to 708) | 32.5% (28.8% to 35.8%) | +95 (+65 to +125) |
| B. Bob-VAD pauses (all), Bob-VAD cut, recorder labels + lengths | val Bob-VAD pauses | 0.510 | 800 | 9420 | 22.4 | 16 | 0.732 (0.714 to 0.751) | 37.1% (30.7% to 42.2%) | 553 (511 to 592) | 39.0% (34.7% to 42.7%) | +114 (+92 to +142) |
| C. Bob-VAD pauses matched to AMI, Bob-VAD cut, AMI labels + lengths | report (fixed) | 0.525 | 950 | 4635 | 18.9 | 16 | 0.735 (0.702 to 0.765) | 32.4% (28.2% to 36.3%) | 678 (630 to 723) | 28.7% (26.1% to 31.1%) | +83 (+38 to +120) |
| C. Bob-VAD pauses matched to AMI, Bob-VAD cut, AMI labels + lengths | val matched pauses | 0.371 | 900 | 4635 | 18.9 | 16 | 0.735 (0.702 to 0.765) | 32.4% (28.2% to 36.3%) | 516 (465 to 570) | 39.2% (34.7% to 43.9%) | +91 (+43 to +142) |
| D. all AMI-eligible pauses, replayed stream cut at reference onset + 200, AMI labels | report (fixed) | 0.525 | 950 | 6090 | 27.0 | 12 | 0.764 (0.719 to 0.812) | 26.3% (23.6% to 29.1%) | 482 (441 to 521) | 34.4% (29.2% to 40.3%) | +100 (+37 to +169) |
| E. = C's pauses, replayed stream cut at reference onset + 200, AMI labels | report (fixed) | 0.525 | 950 | 2718 | 20.9 | 12 | 0.717 (0.676 to 0.770) | 28.6% (25.5% to 31.7%) | 623 (593 to 659) | 29.8% (25.9% to 33.3%) | +61 (+12 to +115) |

## Paired AUC on the same pauses (AMI labels; Bob-found ∩ eligible for rows 2-3)

| a | b | pauses | AUC a | AUC b | b - a | lo | hi | spearman(p_a, p_b) |
|---|---|---|---|---|---|---|---|---|
| standard clip (ref cut, per-clip Bob-sim draw) | replayed stream, ref cut | 6090 | 0.747 | 0.764 | 0.017 | 0.007 | 0.025 | 0.851 |
| replayed stream, ref cut | replayed stream, Bob-VAD cut (Bob's clip) | 2718 | 0.717 | 0.714 | -0.003 | -0.009 | 0.003 | 0.986 |
| standard clip (ref cut) | replayed stream, Bob-VAD cut (Bob's clip) | 4635 | 0.730 | 0.735 | 0.004 | -0.010 | 0.018 | 0.821 |

## Cut-point sweep on the replayed stream (test pauses silent for ≥ 300 ms; same pauses at every cut)

| cut (ms after reference onset) | pauses | AUC | mean p holds | mean p shifts | share answered at θ=0.525, holds | share answered at θ=0.525, shifts |
|---|---|---|---|---|---|---|
| 100 | 4505 | 0.763 | 0.319 | 0.550 | 0.236 | 0.615 |
| 150 | 4505 | 0.762 | 0.319 | 0.551 | 0.239 | 0.621 |
| 200 | 4505 | 0.761 | 0.319 | 0.551 | 0.236 | 0.620 |
| 250 | 4505 | 0.762 | 0.316 | 0.547 | 0.230 | 0.609 |
| 300 | 4505 | 0.761 | 0.310 | 0.539 | 0.220 | 0.586 |

Spearman of p across pauses, cut 100 vs 200: 0.980; 200 vs 300: 0.981; 100 vs 300: 0.965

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
