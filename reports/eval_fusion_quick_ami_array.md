# Evaluation: `data/fusion/manifest_ami_array.parquet`, split `test`

2053 examples, 17.8% shifts. Holds with known pause_ms: 1687/1687 (0 excluded from interruption rates).

Dropped 0 examples whose clip contains the next speaker (`--drop-leak`). Brackets: 95% bootstrap interval, 500 resamples of whole speakers; test has 12 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| smartturn_ft_main_s0 | 100.0% | 0.772 (0.735–0.813) | 0.710 | 0.461 | 0.135 | 0.227 | val |
| fu_q_late_ft_asrp_text | 100.0% | 0.776 (0.738–0.819) | 0.708 | 0.447 | 0.127 | 0.162 | val |
| fu_q_asrp_text | 100.0% | 0.644 (0.595–0.702) | 0.595 | 0.345 | 0.142 | 0.209 | val |
| fu_q_manual_text | 100.0% | 0.811 (0.773–0.851) | 0.723 | 0.466 | 0.112 | 0.154 | val |
| fu_q_manual_text-asrtest | 100.0% | 0.601 (0.537–0.680) | 0.574 | 0.325 | 0.151 | 0.229 | val |

## Fixed timers

| timer | latency (ms) | interruptions |
|---|---|---|
| timer 300 ms | 300 | 71.6% (69.0%–74.3%) |
| timer 500 ms | 500 | 42.6% (37.6%–46.7%) |
| timer 700 ms | 700 | 27.7% (23.7%–30.5%) |
| timer 1000 ms | 1000 | 15.3% (12.7%–17.3%) |
| timer 1500 ms | 1500 | 7.2% (5.6%–8.5%) |
| timer 2000 ms | 2000 | 2.7% (1.8%–3.8%) |

## Operational policy (answer at decision point if p ≥ θ, else wait for the fallback)

| model | fallback ms | θ | θ chosen on val for | mean latency | median latency | interruptions | holds answered early | timer with same interruptions (ms) |
|---|---|---|---|---|---|---|---|---|
| fu_q_asrp_text | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 27.7% (23.7%–30.5%) | 0.0% | 700 |
| fu_q_late_ft_asrp_text | 700 | 0.793 | same interruptions as 700 ms | 700 (700–700) | 700 | 27.7% (23.7%–30.5%) | 0.0% | 700 |
| fu_q_manual_text | 700 | 0.717 | same interruptions as 700 ms | 656 (625–679) | 700 | 27.8% (23.7%–30.6%) | 0.2% | 699 |
| fu_q_manual_text-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 27.7% (23.7%–30.5%) | 0.0% | 700 |
| smartturn_ft_main_s0 | 700 | 0.960 | same interruptions as 700 ms | 700 (700–700) | 700 | 27.7% (23.7%–30.5%) | 0.0% | 700 |
| fu_q_asrp_text | 1500 | 0.235 | same interruptions as 700 ms | 868 (795–939) | 1500 | 37.2% (26.2%–45.7%) | 34.4% | 550 |
| fu_q_late_ft_asrp_text | 1500 | 0.219 | same interruptions as 700 ms | 598 (494–690) | 200 | 30.9% (23.5%–37.8%) | 27.6% | 652 |
| fu_q_manual_text | 1500 | 0.165 | same interruptions as 700 ms | 481 (416–539) | 200 | 35.2% (30.2%–39.5%) | 32.0% | 583 |
| fu_q_manual_text-asrtest | 1500 | 0.258 | same interruptions as 700 ms | 910 (847–982) | 1500 | 36.5% (25.6%–44.8%) | 33.0% | 562 |
| smartturn_ft_main_s0 | 1500 | 0.272 | same interruptions as 700 ms | 619 (491–734) | 200 | 30.9% (23.8%–37.4%) | 27.3% | 653 |
| fu_q_asrp_text | 1500 | 0.210 | same latency as 700 ms | 633 (571–698) | 200 | 49.1% (38.2%–58.0%) | 47.8% | 438 |
| fu_q_late_ft_asrp_text | 1500 | 0.259 | same latency as 700 ms | 690 (559–796) | 200 | 26.6% (20.2%–32.4%) | 22.5% | 725 |
| fu_q_manual_text | 1500 | 0.224 | same latency as 700 ms | 591 (519–672) | 200 | 25.2% (21.0%–28.8%) | 20.9% | 754 |
| fu_q_manual_text-asrtest | 1500 | 0.210 | same latency as 700 ms | 655 (583–733) | 200 | 52.1% (39.5%–60.8%) | 50.2% | 409 |
| smartturn_ft_main_s0 | 1500 | 0.323 | same latency as 700 ms | 687 (533–810) | 200 | 27.7% (21.1%–33.8%) | 23.6% | 701 |

![latency vs interruptions](eval_fusion_quick_ami_array.png)
