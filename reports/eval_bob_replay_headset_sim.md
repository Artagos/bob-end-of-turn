# Evaluation: `<tmp>/headset_sim/bob_replay_headset_sim.parquet`, split `test`

1810 examples, 15.3% shifts. Holds with known pause_ms: 1533/1533 (0 excluded from interruption rates).

Brackets: 95% bootstrap interval, 1000 resamples of whole sessions; test has 11 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| lgbm-ami_headset | 100.0% | 0.672 (0.621–0.721) | 0.500 | 0.000 | 0.125 | 0.500 | default |
| lgbm_text-ami_headset | 100.0% | 0.681 (0.638–0.728) | 0.500 | 0.000 | 0.126 | 0.500 | default |
| lr-ami_headset | 100.0% | 0.702 (0.651–0.750) | 0.527 | 0.111 | 0.119 | 0.500 | default |
| lr_text-ami_headset | 100.0% | 0.728 (0.683–0.768) | 0.530 | 0.119 | 0.119 | 0.500 | default |
| smartturn_v3 | 100.0% | 0.636 (0.580–0.691) | 0.592 | 0.308 | 0.329 | 0.500 | default |

## Fixed timers

| timer | latency (ms) | interruptions |
|---|---|---|
| timer 300 ms | 300 | 82.8% (78.4%–85.4%) |
| timer 500 ms | 500 | 56.6% (49.8%–61.3%) |
| timer 700 ms | 700 | 39.1% (32.2%–43.8%) |
| timer 1000 ms | 1000 | 21.0% (16.1%–25.5%) |
| timer 1500 ms | 1500 | 9.5% (7.4%–11.5%) |
| timer 2000 ms | 2000 | 4.0% (3.2%–4.6%) |

## Operational policy (answer at decision point if p ≥ θ, else wait for the fallback)

| model | fallback ms | θ | θ chosen on val for | mean latency | median latency | interruptions | holds answered early | timer with same interruptions (ms) |
|---|---|---|---|---|---|---|---|---|
| lgbm-ami_headset | 700 | 0.500 | classification threshold | 700 (700–700) | 700 | 39.1% (32.2%–43.8%) | 0.0% | 700 |
| lgbm_text-ami_headset | 700 | 0.500 | classification threshold | 700 (700–700) | 700 | 39.1% (32.2%–43.8%) | 0.0% | 700 |
| lr-ami_headset | 700 | 0.500 | classification threshold | 669 (655–688) | 700 | 39.8% (32.8%–44.6%) | 0.8% | 687 |
| lr_text-ami_headset | 700 | 0.500 | classification threshold | 668 (652–685) | 700 | 39.4% (32.4%–44.1%) | 0.5% | 695 |
| smartturn_v3 | 700 | 0.500 | classification threshold | 391 (333–455) | 200 | 63.7% (56.7%–69.1%) | 43.2% | 425 |
| lgbm-ami_headset | 1500 | 0.500 | classification threshold | 1500 (1500–1500) | 1500 | 9.5% (7.4%–11.5%) | 0.0% | 1500 |
| lgbm_text-ami_headset | 1500 | 0.500 | classification threshold | 1500 (1500–1500) | 1500 | 9.5% (7.4%–11.5%) | 0.0% | 1500 |
| lr-ami_headset | 1500 | 0.500 | classification threshold | 1420 (1383–1469) | 1500 | 10.2% (7.8%–13.0%) | 0.8% | 1437 |
| lr_text-ami_headset | 1500 | 0.500 | classification threshold | 1416 (1375–1460) | 1500 | 9.8% (7.7%–12.2%) | 0.5% | 1457 |
| smartturn_v3 | 1500 | 0.500 | classification threshold | 697 (546–863) | 200 | 47.9% (40.3%–55.0%) | 43.2% | 581 |

![latency vs interruptions](eval_bob_replay_headset_sim.png)
