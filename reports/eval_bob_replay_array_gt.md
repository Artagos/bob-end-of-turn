# Evaluation: `<tmp>/array/bob_replay_array_gt.parquet`, split `test`

1055 examples, 13.9% shifts. Holds with known pause_ms: 908/908 (0 excluded from interruption rates).

Brackets: 95% bootstrap interval, 1000 resamples of whole sessions; test has 3 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| lgbm-ami_array | 100.0% | 0.635 (0.609–0.697) | 0.500 | 0.000 | 0.117 | 0.500 | default |
| lgbm_text-ami_array | 100.0% | 0.520 (0.498–0.579) | 0.500 | 0.000 | 0.129 | 0.500 | default |
| lr-ami_array | 100.0% | 0.636 (0.633–0.642) | 0.500 | 0.000 | 0.119 | 0.500 | default |
| lr_text-ami_array | 100.0% | 0.546 (0.541–0.562) | 0.498 | 0.000 | 0.133 | 0.500 | default |
| smartturn_v3 | 100.0% | 0.600 (0.590–0.608) | 0.529 | 0.224 | 0.266 | 0.500 | default |

## Fixed timers

| timer | latency (ms) | interruptions |
|---|---|---|
| timer 300 ms | 300 | 77.2% (72.0%–79.0%) |
| timer 500 ms | 500 | 47.8% (34.1%–52.0%) |
| timer 700 ms | 700 | 30.7% (20.9%–34.4%) |
| timer 1000 ms | 1000 | 16.3% (10.9%–18.9%) |
| timer 1500 ms | 1500 | 6.6% (5.7%–7.0%) |
| timer 2000 ms | 2000 | 1.9% (1.5%–2.4%) |

## Operational policy (answer at decision point if p ≥ θ, else wait for the fallback)

| model | fallback ms | θ | θ chosen on val for | mean latency | median latency | interruptions | holds answered early | timer with same interruptions (ms) |
|---|---|---|---|---|---|---|---|---|
| lgbm-ami_array | 700 | 0.500 | classification threshold | 700 (700–700) | 700 | 30.7% (20.9%–34.4%) | 0.0% | 700 |
| lgbm_text-ami_array | 700 | 0.500 | classification threshold | 700 (700–700) | 700 | 30.7% (20.9%–34.4%) | 0.0% | 700 |
| lr-ami_array | 700 | 0.500 | classification threshold | 700 (700–700) | 700 | 30.7% (20.9%–34.4%) | 0.0% | 700 |
| lr_text-ami_array | 700 | 0.500 | classification threshold | 700 (700–700) | 700 | 30.9% (20.9%–34.4%) | 0.3% | 698 |
| smartturn_v3 | 700 | 0.500 | classification threshold | 516 (480–538) | 700 | 50.2% (42.7%–53.5%) | 30.9% | 478 |
| lgbm-ami_array | 1500 | 0.500 | classification threshold | 1500 (1500–1500) | 1500 | 6.6% (5.7%–7.0%) | 0.0% | 1500 |
| lgbm_text-ami_array | 1500 | 0.500 | classification threshold | 1500 (1500–1500) | 1500 | 6.6% (5.7%–7.0%) | 0.0% | 1500 |
| lr-ami_array | 1500 | 0.500 | classification threshold | 1500 (1500–1500) | 1500 | 6.6% (5.7%–7.0%) | 0.0% | 1500 |
| lr_text-ami_array | 1500 | 0.500 | classification threshold | 1500 (1500–1500) | 1500 | 6.9% (5.7%–7.4%) | 0.3% | 1481 |
| smartturn_v3 | 1500 | 0.500 | classification threshold | 1022 (929–1078) | 1500 | 34.6% (33.6%–35.2%) | 30.9% | 658 |

![latency vs interruptions](eval_bob_replay_array_gt.png)
