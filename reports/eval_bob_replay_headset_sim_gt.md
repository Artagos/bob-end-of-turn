# Evaluation: `<tmp>/headset_sim/bob_replay_headset_sim_gt.parquet`, split `test`

864 examples, 12.4% shifts. Holds with known pause_ms: 757/757 (0 excluded from interruption rates).

Brackets: 95% bootstrap interval, 1000 resamples of whole sessions; test has 11 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| lgbm-ami_headset | 100.0% | 0.671 (0.607–0.737) | 0.500 | 0.000 | 0.107 | 0.500 | default |
| lgbm_text-ami_headset | 100.0% | 0.700 (0.652–0.763) | 0.500 | 0.000 | 0.109 | 0.500 | default |
| lr-ami_headset | 100.0% | 0.719 (0.661–0.797) | 0.519 | 0.085 | 0.101 | 0.500 | default |
| lr_text-ami_headset | 100.0% | 0.740 (0.668–0.801) | 0.534 | 0.133 | 0.105 | 0.500 | default |
| smartturn_v3 | 100.0% | 0.655 (0.580–0.728) | 0.598 | 0.268 | 0.332 | 0.500 | default |

## Fixed timers

| timer | latency (ms) | interruptions |
|---|---|---|
| timer 300 ms | 300 | 77.8% (74.9%–81.0%) |
| timer 500 ms | 500 | 47.8% (41.8%–52.8%) |
| timer 700 ms | 700 | 30.6% (25.8%–34.3%) |
| timer 1000 ms | 1000 | 16.4% (14.0%–18.5%) |
| timer 1500 ms | 1500 | 7.5% (5.4%–9.7%) |
| timer 2000 ms | 2000 | 2.1% (1.1%–3.6%) |

## Operational policy (answer at decision point if p ≥ θ, else wait for the fallback)

| model | fallback ms | θ | θ chosen on val for | mean latency | median latency | interruptions | holds answered early | timer with same interruptions (ms) |
|---|---|---|---|---|---|---|---|---|
| lgbm-ami_headset | 700 | 0.500 | classification threshold | 700 (700–700) | 700 | 30.6% (25.8%–34.3%) | 0.0% | 700 |
| lgbm_text-ami_headset | 700 | 0.500 | classification threshold | 700 (700–700) | 700 | 30.6% (25.8%–34.3%) | 0.0% | 700 |
| lr-ami_headset | 700 | 0.500 | classification threshold | 677 (648–694) | 700 | 31.2% (26.2%–34.8%) | 0.8% | 694 |
| lr_text-ami_headset | 700 | 0.500 | classification threshold | 663 (633–686) | 700 | 31.0% (25.9%–34.7%) | 0.7% | 696 |
| smartturn_v3 | 700 | 0.500 | classification threshold | 387 (323–443) | 200 | 58.1% (51.2%–63.8%) | 43.1% | 410 |
| lgbm-ami_headset | 1500 | 0.500 | classification threshold | 1500 (1500–1500) | 1500 | 7.5% (5.4%–9.7%) | 0.0% | 1500 |
| lgbm_text-ami_headset | 1500 | 0.500 | classification threshold | 1500 (1500–1500) | 1500 | 7.5% (5.4%–9.7%) | 0.0% | 1500 |
| lr-ami_headset | 1500 | 0.500 | classification threshold | 1439 (1366–1485) | 1500 | 8.2% (6.0%–10.5%) | 0.8% | 1445 |
| lr_text-ami_headset | 1500 | 0.500 | classification threshold | 1403 (1326–1465) | 1500 | 8.2% (5.9%–10.5%) | 0.7% | 1445 |
| smartturn_v3 | 1500 | 0.500 | classification threshold | 686 (519–833) | 200 | 46.0% (37.8%–54.4%) | 43.1% | 516 |

![latency vs interruptions](eval_bob_replay_headset_sim_gt.png)
