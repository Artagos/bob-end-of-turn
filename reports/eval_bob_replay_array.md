# Evaluation: `<tmp>/array/bob_replay_array.parquet`, split `test`

2072 examples, 4.8% shifts. Holds with known pause_ms: 1973/1973 (0 excluded from interruption rates).

Brackets: 95% bootstrap interval, 1000 resamples of whole sessions; test has 3 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| lgbm-ami_array | 100.0% | 0.692 (0.674–0.760) | 0.500 | 0.000 | 0.057 | 0.500 | default |
| lgbm_text-ami_array | 100.0% | 0.608 (0.543–0.685) | 0.500 | 0.000 | 0.072 | 0.500 | default |
| lr-ami_array | 100.0% | 0.693 (0.650–0.754) | 0.500 | 0.000 | 0.061 | 0.500 | default |
| lr_text-ami_array | 100.0% | 0.680 (0.617–0.747) | 0.499 | 0.000 | 0.077 | 0.500 | default |
| smartturn_v3 | 100.0% | 0.588 (0.547–0.714) | 0.552 | 0.108 | 0.255 | 0.500 | default |

## Fixed timers

| timer | latency (ms) | interruptions |
|---|---|---|
| timer 300 ms | 300 | 80.0% (67.5%–85.9%) |
| timer 500 ms | 500 | 53.3% (33.8%–61.9%) |
| timer 700 ms | 700 | 36.6% (18.7%–46.0%) |
| timer 1000 ms | 1000 | 18.9% (9.8%–24.7%) |
| timer 1500 ms | 1500 | 8.1% (5.6%–10.4%) |
| timer 2000 ms | 2000 | 3.5% (2.8%–4.2%) |

## Operational policy (answer at decision point if p ≥ θ, else wait for the fallback)

| model | fallback ms | θ | θ chosen on val for | mean latency | median latency | interruptions | holds answered early | timer with same interruptions (ms) |
|---|---|---|---|---|---|---|---|---|
| lgbm-ami_array | 700 | 0.500 | classification threshold | 700 (700–700) | 700 | 36.6% (18.7%–46.0%) | 0.1% | 700 |
| lgbm_text-ami_array | 700 | 0.500 | classification threshold | 700 (700–700) | 700 | 36.6% (18.7%–46.0%) | 0.0% | 700 |
| lr-ami_array | 700 | 0.500 | classification threshold | 700 (700–700) | 700 | 36.6% (18.7%–46.0%) | 0.0% | 700 |
| lr_text-ami_array | 700 | 0.500 | classification threshold | 700 (700–700) | 700 | 36.7% (18.7%–46.0%) | 0.3% | 699 |
| smartturn_v3 | 700 | 0.500 | classification threshold | 483 (400–524) | 700 | 55.7% (41.2%–60.8%) | 33.1% | 469 |
| lgbm-ami_array | 1500 | 0.500 | classification threshold | 1500 (1500–1500) | 1500 | 8.2% (5.6%–10.6%) | 0.1% | 1495 |
| lgbm_text-ami_array | 1500 | 0.500 | classification threshold | 1500 (1500–1500) | 1500 | 8.1% (5.6%–10.4%) | 0.0% | 1500 |
| lr-ami_array | 1500 | 0.500 | classification threshold | 1500 (1500–1500) | 1500 | 8.1% (5.6%–10.4%) | 0.0% | 1500 |
| lr_text-ami_array | 1500 | 0.500 | classification threshold | 1500 (1500–1500) | 1500 | 8.4% (5.6%–10.7%) | 0.3% | 1477 |
| smartturn_v3 | 1500 | 0.500 | classification threshold | 935 (720–1043) | 1500 | 38.1% (32.8%–40.6%) | 33.1% | 663 |

![latency vs interruptions](eval_bob_replay_array.png)
