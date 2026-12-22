# Evaluation: `data/manifests/ami_headset_bobsim.parquet`, split `test`

8201 examples, 7.1% shifts. Holds with known pause_ms: 7617/7617 (0 excluded from interruption rates).

Dropped 1513 examples whose clip contains the next speaker (`--drop-leak`). Subset `reason != 'floor_taken'`: kept 15932/19887 examples (val and test). Brackets: 95% bootstrap interval, 1000 resamples of whole speakers; test has 16 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| smartturn_v3 | 100.0% | 0.585 (0.549–0.619) | 0.561 | 0.152 | 0.364 | 0.347 | val |
| smartturn_v3_fp32 | 21.7% | 0.637 (0.593–0.682) | 0.601 | 0.137 | 0.261 | 0.106 | val |
| lr-ami_headset | 100.0% | 0.681 (0.639–0.723) | 0.633 | 0.196 | 0.082 | 0.184 | val |
| rf-ami_headset | 100.0% | 0.683 (0.644–0.719) | 0.630 | 0.195 | 0.094 | 0.254 | val |
| lgbm-ami_headset | 100.0% | 0.656 (0.621–0.689) | 0.611 | 0.175 | 0.083 | 0.195 | val |
| lr_text-ami_headset | 100.0% | 0.737 (0.697–0.778) | 0.678 | 0.239 | 0.080 | 0.224 | val |
| smartturn_ft_amionly_s0 | 100.0% | 0.769 (0.733–0.806) | 0.701 | 0.251 | 0.164 | 0.431 | val |
| smartturn_ft_frozen_s0 | 100.0% | 0.746 (0.712–0.779) | 0.675 | 0.215 | 0.144 | 0.305 | val |
| smartturn_ft_main_s0 | 100.0% | 0.764 (0.732–0.800) | 0.696 | 0.225 | 0.137 | 0.272 | val |
| smartturn_ft_main_s1 | 100.0% | 0.754 (0.722–0.792) | 0.688 | 0.224 | 0.104 | 0.110 | val |
| smartturn_ft_whisper_amionly_s0 | 100.0% | 0.762 (0.732–0.797) | 0.705 | 0.245 | 0.184 | 0.346 | val |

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
| lgbm-ami_headset | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lr-ami_headset | 700 | 0.871 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lr_text-ami_headset | 700 | 0.744 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| rf-ami_headset | 700 | 0.661 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_amionly_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_frozen_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_main_s0 | 700 | 0.953 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_main_s1 | 700 | 0.982 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_s0 | 700 | 0.893 | same interruptions as 700 ms | 698 (695–700) | 700 | 28.7% (25.8%–32.0%) | 0.1% | 700 |
| smartturn_v3 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_v3_fp32 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 27.7% (23.7%–30.6%) | 0.0% | 717 |
| lgbm-ami_headset | 1500 | 0.230 | same interruptions as 700 ms | 946 (882–1005) | 1500 | 31.4% (29.0%–33.6%) | 26.9% | 659 |
| lr-ami_headset | 1500 | 0.225 | same interruptions as 700 ms | 819 (743–907) | 200 | 30.0% (25.8%–33.5%) | 25.4% | 680 |
| lr_text-ami_headset | 1500 | 0.230 | same interruptions as 700 ms | 676 (595–764) | 200 | 31.8% (27.9%–35.4%) | 27.7% | 652 |
| rf-ami_headset | 1500 | 0.283 | same interruptions as 700 ms | 843 (765–917) | 200 | 32.6% (28.9%–36.2%) | 28.2% | 640 |
| smartturn_ft_amionly_s0 | 1500 | 0.429 | same interruptions as 700 ms | 592 (506–683) | 200 | 33.5% (26.7%–41.8%) | 29.7% | 627 |
| smartturn_ft_frozen_s0 | 1500 | 0.405 | same interruptions as 700 ms | 627 (548–698) | 200 | 33.6% (28.2%–40.2%) | 29.7% | 626 |
| smartturn_ft_main_s0 | 1500 | 0.394 | same interruptions as 700 ms | 625 (524–711) | 200 | 33.1% (26.2%–42.1%) | 29.3% | 633 |
| smartturn_ft_main_s1 | 1500 | 0.157 | same interruptions as 700 ms | 585 (504–654) | 200 | 35.4% (27.3%–44.8%) | 31.8% | 599 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.388 | same interruptions as 700 ms | 612 (515–691) | 200 | 32.6% (25.6%–41.3%) | 28.5% | 640 |
| smartturn_v3 | 1500 | 0.873 | same interruptions as 700 ms | 1030 (957–1093) | 1500 | 32.0% (28.6%–35.5%) | 27.4% | 650 |
| smartturn_v3_fp32 | 1500 | 0.818 | same interruptions as 700 ms | 1048 (935–1178) | 1500 | 26.8% (23.0%–30.4%) | 22.2% | 734 |
| lgbm-ami_headset | 1500 | 0.204 | same latency as 700 ms | 661 (596–734) | 200 | 46.5% (43.4%–49.2%) | 43.5% | 478 |
| lr-ami_headset | 1500 | 0.214 | same latency as 700 ms | 777 (690–867) | 200 | 32.8% (28.4%–36.5%) | 28.6% | 637 |
| lr_text-ami_headset | 1500 | 0.267 | same latency as 700 ms | 750 (658–841) | 200 | 26.6% (23.4%–29.4%) | 21.9% | 737 |
| rf-ami_headset | 1500 | 0.262 | same latency as 700 ms | 734 (671–801) | 200 | 38.3% (34.3%–42.1%) | 34.6% | 563 |
| smartturn_ft_amionly_s0 | 1500 | 0.552 | same latency as 700 ms | 723 (631–810) | 200 | 25.2% (20.2%–32.0%) | 20.2% | 765 |
| smartturn_ft_frozen_s0 | 1500 | 0.467 | same latency as 700 ms | 721 (636–788) | 200 | 28.3% (23.7%–33.6%) | 23.8% | 706 |
| smartturn_ft_main_s0 | 1500 | 0.442 | same latency as 700 ms | 674 (565–764) | 200 | 29.3% (23.2%–37.1%) | 24.9% | 691 |
| smartturn_ft_main_s1 | 1500 | 0.201 | same latency as 700 ms | 634 (548–708) | 200 | 31.5% (24.1%–40.5%) | 27.4% | 657 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.488 | same latency as 700 ms | 725 (615–808) | 200 | 26.9% (21.4%–33.9%) | 22.2% | 732 |
| smartturn_v3 | 1500 | 0.422 | same latency as 700 ms | 679 (627–725) | 200 | 53.1% (48.5%–57.8%) | 50.9% | 422 |
| smartturn_v3_fp32 | 1500 | 0.108 | same latency as 700 ms | 679 (557–814) | 200 | 45.0% (39.5%–50.0%) | 42.8% | 492 |

![latency vs interruptions](eval_ft_ami_headset_bobsim_no_floor_taken.png)
