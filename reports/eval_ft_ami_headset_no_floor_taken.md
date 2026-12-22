# Evaluation: `data/manifests/ami_headset.parquet`, split `test`

8201 examples, 7.1% shifts. Holds with known pause_ms: 7617/7617 (0 excluded from interruption rates).

Dropped 1513 examples whose clip contains the next speaker (`--drop-leak`). Subset `reason != 'floor_taken'`: kept 15932/19887 examples (val and test). Brackets: 95% bootstrap interval, 1000 resamples of whole speakers; test has 16 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| smartturn_v3 | 100.0% | 0.625 (0.600–0.655) | 0.601 | 0.172 | 0.247 | 0.083 | val |
| smartturn_v3_fp32 | 21.7% | 0.675 (0.627–0.737) | 0.638 | 0.158 | 0.181 | 0.051 | val |
| lr | 100.0% | 0.718 (0.680–0.754) | 0.671 | 0.228 | 0.079 | 0.189 | val |
| rf | 100.0% | 0.735 (0.702–0.770) | 0.670 | 0.208 | 0.080 | 0.180 | val |
| lgbm | 100.0% | 0.725 (0.691–0.761) | 0.662 | 0.205 | 0.077 | 0.180 | val |
| lr_text | 100.0% | 0.742 (0.707–0.779) | 0.683 | 0.233 | 0.080 | 0.196 | val |
| smartturn_ft_amionly_s0 | 100.0% | 0.803 (0.773–0.836) | 0.739 | 0.287 | 0.158 | 0.431 | val |
| smartturn_ft_frozen_s0 | 100.0% | 0.783 (0.760–0.809) | 0.718 | 0.273 | 0.120 | 0.333 | val |
| smartturn_ft_main_s0 | 100.0% | 0.792 (0.770–0.823) | 0.718 | 0.251 | 0.126 | 0.260 | val |
| smartturn_ft_main_s1 | 100.0% | 0.775 (0.747–0.807) | 0.706 | 0.237 | 0.119 | 0.104 | val |
| smartturn_ft_whisper_amionly_s0 | 100.0% | 0.781 (0.749–0.820) | 0.718 | 0.265 | 0.169 | 0.320 | val |

## Fixed timers

| timer | latency (ms) | interruptions |
|---|---|---|
| timer 300 ms | 300 | 72.4% (70.1%–75.1%) |
| timer 500 ms | 500 | 44.0% (40.8%–48.3%) |
| timer 700 ms | 700 | 28.7% (25.7%–32.0%) |
| timer 1000 ms | 1000 | 16.2% (14.3%–18.1%) |
| timer 1500 ms | 1500 | 7.4% (6.3%–8.4%) |
| timer 2000 ms | 2000 | 3.3% (2.8%–3.9%) |

## Operational policy (answer at decision point if p ≥ θ, else wait for the fallback)

| model | fallback ms | θ | θ chosen on val for | mean latency | median latency | interruptions | holds answered early | timer with same interruptions (ms) |
|---|---|---|---|---|---|---|---|---|
| lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lr | 700 | 0.851 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lr_text | 700 | 0.797 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| rf | 700 | 0.651 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_amionly_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_frozen_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_main_s0 | 700 | 0.940 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_s0 | 700 | 0.893 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.8%–32.1%) | 0.0% | 700 |
| smartturn_v3 | 700 | 0.988 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.1%) | 0.1% | 699 |
| smartturn_v3_fp32 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 27.7% (23.7%–30.6%) | 0.0% | 717 |
| lgbm | 1500 | 0.195 | same interruptions as 700 ms | 694 (606–774) | 200 | 32.5% (29.2%–35.6%) | 28.5% | 643 |
| lr | 1500 | 0.210 | same interruptions as 700 ms | 725 (627–813) | 200 | 30.1% (26.0%–33.9%) | 25.7% | 679 |
| lr_text | 1500 | 0.235 | same interruptions as 700 ms | 694 (609–769) | 200 | 30.3% (26.4%–34.1%) | 26.0% | 675 |
| rf | 1500 | 0.233 | same interruptions as 700 ms | 699 (602–774) | 200 | 30.8% (26.9%–35.4%) | 26.6% | 668 |
| smartturn_ft_amionly_s0 | 1500 | 0.369 | same interruptions as 700 ms | 503 (416–583) | 200 | 33.1% (25.9%–40.5%) | 29.4% | 633 |
| smartturn_ft_frozen_s0 | 1500 | 0.284 | same interruptions as 700 ms | 541 (470–619) | 200 | 34.0% (28.7%–38.7%) | 30.5% | 620 |
| smartturn_ft_main_s0 | 1500 | 0.282 | same interruptions as 700 ms | 516 (430–589) | 200 | 35.2% (29.0%–42.1%) | 31.7% | 602 |
| smartturn_ft_main_s1 | 1500 | 0.144 | same interruptions as 700 ms | 527 (436–609) | 200 | 35.3% (28.1%–42.4%) | 31.9% | 601 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.310 | same interruptions as 700 ms | 554 (464–627) | 200 | 33.2% (25.8%–42.3%) | 29.4% | 631 |
| smartturn_v3 | 1500 | 0.490 | same interruptions as 700 ms | 923 (840–1007) | 1500 | 34.1% (28.7%–38.2%) | 30.0% | 619 |
| smartturn_v3_fp32 | 1500 | 0.171 | same interruptions as 700 ms | 802 (645–966) | 200 | 31.8% (27.4%–36.8%) | 28.3% | 652 |
| lgbm | 1500 | 0.200 | same latency as 700 ms | 761 (676–836) | 200 | 28.6% (25.7%–31.4%) | 24.2% | 701 |
| lr | 1500 | 0.223 | same latency as 700 ms | 790 (682–883) | 200 | 27.8% (24.2%–31.4%) | 23.1% | 715 |
| lr_text | 1500 | 0.264 | same latency as 700 ms | 748 (654–833) | 200 | 26.5% (23.3%–29.4%) | 21.8% | 740 |
| rf | 1500 | 0.248 | same latency as 700 ms | 748 (647–827) | 200 | 27.5% (23.6%–31.8%) | 22.8% | 722 |
| smartturn_ft_amionly_s0 | 1500 | 0.637 | same latency as 700 ms | 730 (609–819) | 200 | 21.1% (17.1%–25.9%) | 15.8% | 857 |
| smartturn_ft_frozen_s0 | 1500 | 0.418 | same latency as 700 ms | 696 (607–767) | 200 | 25.2% (21.7%–28.4%) | 20.5% | 765 |
| smartturn_ft_main_s0 | 1500 | 0.487 | same latency as 700 ms | 694 (574–783) | 200 | 23.8% (19.5%–28.4%) | 18.9% | 798 |
| smartturn_ft_main_s1 | 1500 | 0.302 | same latency as 700 ms | 676 (566–768) | 200 | 26.8% (21.4%–32.6%) | 22.3% | 734 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.539 | same latency as 700 ms | 721 (607–807) | 200 | 22.6% (18.0%–28.6%) | 17.3% | 823 |
| smartturn_v3 | 1500 | 0.216 | same latency as 700 ms | 763 (696–847) | 200 | 41.2% (35.3%–45.9%) | 38.1% | 530 |
| smartturn_v3_fp32 | 1500 | 0.030 | same latency as 700 ms | 597 (460–738) | 200 | 43.4% (37.8%–49.6%) | 41.3% | 506 |

![latency vs interruptions](eval_ft_ami_headset_no_floor_taken.png)
