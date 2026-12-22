# Evaluation: `data/manifests/ami_array.parquet`, split `test`

8201 examples, 7.1% shifts. Holds with known pause_ms: 7617/7617 (0 excluded from interruption rates).

Dropped 1513 examples whose clip contains the next speaker (`--drop-leak`). Subset `reason != 'floor_taken'`: kept 15932/19887 examples (val and test). Brackets: 95% bootstrap interval, 1000 resamples of whole speakers; test has 16 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| smartturn_v3 | 100.0% | 0.601 (0.574–0.626) | 0.578 | 0.159 | 0.303 | 0.131 | val |
| smartturn_v3_fp32 | 21.7% | 0.627 (0.584–0.677) | 0.607 | 0.132 | 0.214 | 0.013 | val |
| lr | 100.0% | 0.694 (0.657–0.726) | 0.637 | 0.205 | 0.079 | 0.205 | val |
| rf | 100.0% | 0.696 (0.668–0.725) | 0.647 | 0.207 | 0.083 | 0.224 | val |
| lgbm | 100.0% | 0.703 (0.675–0.732) | 0.649 | 0.219 | 0.078 | 0.217 | val |
| lr_text | 100.0% | 0.757 (0.724–0.791) | 0.692 | 0.272 | 0.081 | 0.296 | val |
| smartturn_ft_amionly_s0 | 100.0% | 0.768 (0.729–0.807) | 0.706 | 0.252 | 0.188 | 0.504 | val |
| smartturn_ft_frozen_s0 | 100.0% | 0.745 (0.709–0.779) | 0.684 | 0.221 | 0.152 | 0.322 | val |
| smartturn_ft_main_s0 | 100.0% | 0.780 (0.749–0.817) | 0.710 | 0.233 | 0.132 | 0.285 | val |
| smartturn_ft_main_s1 | 100.0% | 0.746 (0.699–0.789) | 0.687 | 0.226 | 0.133 | 0.212 | val |
| smartturn_ft_whisper_amionly_s0 | 100.0% | 0.782 (0.742–0.820) | 0.719 | 0.252 | 0.202 | 0.383 | val |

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
| lgbm | 700 | 0.475 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.0%) | 0.0% | 700 |
| lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lr_text | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| rf | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_amionly_s0 | 700 | 0.929 | same interruptions as 700 ms | 695 (691–698) | 700 | 28.8% (25.8%–32.1%) | 0.2% | 698 |
| smartturn_ft_frozen_s0 | 700 | 0.973 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.0%) | 0.0% | 700 |
| smartturn_ft_main_s0 | 700 | 0.950 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_main_s1 | 700 | 0.983 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_v3 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_v3_fp32 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 27.7% (23.7%–30.6%) | 0.0% | 717 |
| lgbm | 1500 | 0.220 | same interruptions as 700 ms | 754 (689–827) | 200 | 31.8% (27.0%–36.1%) | 27.5% | 653 |
| lr | 1500 | 0.212 | same interruptions as 700 ms | 761 (650–890) | 200 | 33.0% (26.5%–38.9%) | 29.1% | 635 |
| lr_text | 1500 | 0.259 | same interruptions as 700 ms | 652 (589–724) | 200 | 30.5% (27.0%–33.7%) | 26.3% | 672 |
| rf | 1500 | 0.242 | same interruptions as 700 ms | 757 (674–843) | 200 | 32.6% (27.2%–37.3%) | 28.5% | 640 |
| smartturn_ft_amionly_s0 | 1500 | 0.502 | same interruptions as 700 ms | 565 (483–663) | 200 | 34.2% (25.7%–41.6%) | 30.7% | 617 |
| smartturn_ft_frozen_s0 | 1500 | 0.435 | same interruptions as 700 ms | 630 (551–714) | 200 | 32.6% (26.3%–38.3%) | 28.9% | 640 |
| smartturn_ft_main_s0 | 1500 | 0.378 | same interruptions as 700 ms | 529 (439–624) | 200 | 34.4% (26.6%–42.8%) | 31.0% | 614 |
| smartturn_ft_main_s1 | 1500 | 0.276 | same interruptions as 700 ms | 590 (489–720) | 200 | 35.9% (26.6%–44.8%) | 32.5% | 592 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.421 | same interruptions as 700 ms | 536 (448–635) | 200 | 34.0% (25.3%–42.6%) | 30.5% | 619 |
| smartturn_v3 | 1500 | 0.772 | same interruptions as 700 ms | 1024 (960–1088) | 1500 | 32.2% (28.5%–36.3%) | 27.8% | 647 |
| smartturn_v3_fp32 | 1500 | 0.530 | same interruptions as 700 ms | 1048 (855–1232) | 1500 | 28.2% (23.8%–32.4%) | 23.4% | 708 |
| lgbm | 1500 | 0.215 | same latency as 700 ms | 712 (645–789) | 200 | 33.9% (28.9%–38.4%) | 29.9% | 622 |
| lr | 1500 | 0.215 | same latency as 700 ms | 779 (663–912) | 200 | 31.6% (25.3%–37.4%) | 27.7% | 656 |
| lr_text | 1500 | 0.323 | same latency as 700 ms | 785 (700–862) | 200 | 22.6% (20.0%–24.8%) | 17.6% | 824 |
| rf | 1500 | 0.242 | same latency as 700 ms | 757 (674–843) | 200 | 32.6% (27.2%–37.3%) | 28.5% | 640 |
| smartturn_ft_amionly_s0 | 1500 | 0.639 | same latency as 700 ms | 745 (644–861) | 200 | 24.1% (18.0%–30.2%) | 19.2% | 790 |
| smartturn_ft_frozen_s0 | 1500 | 0.502 | same latency as 700 ms | 728 (648–812) | 200 | 27.6% (22.5%–32.5%) | 23.4% | 718 |
| smartturn_ft_main_s0 | 1500 | 0.476 | same latency as 700 ms | 701 (589–799) | 200 | 27.0% (21.0%–34.3%) | 22.7% | 730 |
| smartturn_ft_main_s1 | 1500 | 0.399 | same latency as 700 ms | 708 (605–832) | 200 | 28.9% (21.5%–36.5%) | 24.8% | 696 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.648 | same latency as 700 ms | 734 (624–844) | 200 | 23.6% (17.5%–29.8%) | 18.8% | 801 |
| smartturn_v3 | 1500 | 0.432 | same latency as 700 ms | 768 (700–837) | 200 | 44.9% (40.1%–49.7%) | 42.1% | 492 |
| smartturn_v3_fp32 | 1500 | 0.030 | same latency as 700 ms | 638 (475–822) | 200 | 47.5% (41.2%–53.2%) | 45.8% | 470 |

![latency vs interruptions](eval_ft_ami_array_no_floor_taken.png)
