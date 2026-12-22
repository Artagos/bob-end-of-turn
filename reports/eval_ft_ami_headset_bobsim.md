# Evaluation: `data/manifests/ami_headset_bobsim.parquet`, split `test`

10175 examples, 25.1% shifts. Holds with known pause_ms: 7617/7617 (0 excluded from interruption rates).

Dropped 1513 examples whose clip contains the next speaker (`--drop-leak`). Brackets: 95% bootstrap interval, 1000 resamples of whole speakers; test has 16 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| smartturn_v3 | 100.0% | 0.586 (0.554–0.612) | 0.564 | 0.408 | 0.355 | 0.339 | val |
| smartturn_v3_fp32 | 20.2% | 0.625 (0.575–0.678) | 0.582 | 0.333 | 0.289 | 0.108 | val |
| lr-ami_headset | 100.0% | 0.676 (0.640–0.712) | 0.633 | 0.464 | 0.178 | 0.187 | val |
| rf-ami_headset | 100.0% | 0.677 (0.644–0.708) | 0.625 | 0.456 | 0.174 | 0.252 | val |
| lgbm-ami_headset | 100.0% | 0.646 (0.615–0.677) | 0.595 | 0.442 | 0.183 | 0.186 | val |
| lr_text-ami_headset | 100.0% | 0.748 (0.709–0.787) | 0.692 | 0.531 | 0.163 | 0.205 | val |
| smartturn_ft_amionly_s0 | 100.0% | 0.773 (0.739–0.809) | 0.699 | 0.537 | 0.181 | 0.387 | val |
| smartturn_ft_frozen_s0 | 100.0% | 0.754 (0.722–0.786) | 0.682 | 0.517 | 0.174 | 0.311 | val |
| smartturn_ft_main_s0 | 100.0% | 0.770 (0.736–0.804) | 0.691 | 0.526 | 0.167 | 0.264 | val |
| smartturn_ft_main_s1 | 100.0% | 0.749 (0.717–0.786) | 0.679 | 0.514 | 0.171 | 0.101 | val |
| smartturn_ft_whisper_amionly_s0 | 100.0% | 0.770 (0.738–0.805) | 0.700 | 0.537 | 0.191 | 0.329 | val |

## Fixed timers

| timer | latency (ms) | interruptions |
|---|---|---|
| timer 300 ms | 300 | 72.4% (70.0%–75.1%) |
| timer 500 ms | 500 | 44.0% (40.5%–48.2%) |
| timer 700 ms | 700 | 28.7% (25.7%–32.1%) |
| timer 1000 ms | 1000 | 16.2% (14.2%–18.1%) |
| timer 1500 ms | 1500 | 7.4% (6.3%–8.3%) |
| timer 2000 ms | 2000 | 3.3% (2.8%–3.9%) |

## Operational policy (answer at decision point if p ≥ θ, else wait for the fallback)

| model | fallback ms | θ | θ chosen on val for | mean latency | median latency | interruptions | holds answered early | timer with same interruptions (ms) |
|---|---|---|---|---|---|---|---|---|
| lgbm-ami_headset | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lr-ami_headset | 700 | 0.871 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lr_text-ami_headset | 700 | 0.793 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| rf-ami_headset | 700 | 0.661 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_amionly_s0 | 700 | 0.960 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_frozen_s0 | 700 | 0.983 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s0 | 700 | 0.956 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s1 | 700 | 0.982 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_s0 | 700 | 0.893 | same interruptions as 700 ms | 699 (698–700) | 700 | 28.7% (25.7%–32.1%) | 0.1% | 700 |
| smartturn_v3 | 700 | 0.989 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_v3_fp32 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 27.7% (23.7%–30.7%) | 0.0% | 717 |
| lgbm-ami_headset | 1500 | 0.230 | same interruptions as 700 ms | 945 (888–990) | 1500 | 31.6% (29.1%–33.9%) | 27.0% | 656 |
| lr-ami_headset | 1500 | 0.224 | same interruptions as 700 ms | 845 (785–909) | 200 | 30.3% (26.0%–33.8%) | 25.8% | 675 |
| lr_text-ami_headset | 1500 | 0.231 | same interruptions as 700 ms | 644 (578–710) | 200 | 31.8% (27.5%–35.3%) | 27.6% | 653 |
| rf-ami_headset | 1500 | 0.283 | same interruptions as 700 ms | 837 (783–885) | 200 | 32.5% (28.9%–36.1%) | 28.1% | 642 |
| smartturn_ft_amionly_s0 | 1500 | 0.422 | same interruptions as 700 ms | 581 (504–649) | 200 | 34.0% (27.0%–42.4%) | 30.3% | 619 |
| smartturn_ft_frozen_s0 | 1500 | 0.407 | same interruptions as 700 ms | 636 (570–691) | 200 | 33.4% (27.9%–39.7%) | 29.4% | 629 |
| smartturn_ft_main_s0 | 1500 | 0.397 | same interruptions as 700 ms | 613 (530–687) | 200 | 32.9% (26.1%–41.6%) | 29.1% | 636 |
| smartturn_ft_main_s1 | 1500 | 0.157 | same interruptions as 700 ms | 603 (511–687) | 200 | 35.4% (27.5%–45.0%) | 31.8% | 599 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.381 | same interruptions as 700 ms | 598 (522–664) | 200 | 33.0% (25.9%–41.4%) | 29.0% | 634 |
| smartturn_v3 | 1500 | 0.873 | same interruptions as 700 ms | 1038 (976–1093) | 1500 | 32.0% (28.5%–35.6%) | 27.4% | 650 |
| smartturn_v3_fp32 | 1500 | 0.753 | same interruptions as 700 ms | 1010 (902–1108) | 1500 | 28.9% (25.4%–32.2%) | 24.7% | 696 |
| lgbm-ami_headset | 1500 | 0.200 | same latency as 700 ms | 631 (586–683) | 200 | 49.2% (46.0%–52.3%) | 46.5% | 454 |
| lr-ami_headset | 1500 | 0.183 | same latency as 700 ms | 665 (605–726) | 200 | 41.4% (36.0%–45.6%) | 38.2% | 528 |
| lr_text-ami_headset | 1500 | 0.235 | same latency as 700 ms | 655 (588–723) | 200 | 31.1% (26.9%–34.6%) | 26.8% | 663 |
| rf-ami_headset | 1500 | 0.242 | same latency as 700 ms | 638 (594–678) | 200 | 44.4% (39.8%–48.7%) | 41.3% | 497 |
| smartturn_ft_amionly_s0 | 1500 | 0.459 | same latency as 700 ms | 618 (539–688) | 200 | 31.6% (24.9%–39.6%) | 27.4% | 656 |
| smartturn_ft_frozen_s0 | 1500 | 0.390 | same latency as 700 ms | 616 (553–670) | 200 | 34.8% (29.0%–41.2%) | 31.0% | 608 |
| smartturn_ft_main_s0 | 1500 | 0.353 | same latency as 700 ms | 566 (483–638) | 200 | 36.3% (29.1%–45.2%) | 32.9% | 588 |
| smartturn_ft_main_s1 | 1500 | 0.129 | same latency as 700 ms | 556 (469–637) | 200 | 38.7% (30.3%–48.2%) | 35.6% | 558 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.388 | same latency as 700 ms | 604 (526–671) | 200 | 32.7% (25.6%–40.9%) | 28.6% | 639 |
| smartturn_v3 | 1500 | 0.455 | same latency as 700 ms | 699 (640–756) | 200 | 51.8% (47.1%–57.0%) | 49.3% | 433 |
| smartturn_v3_fp32 | 1500 | 0.120 | same latency as 700 ms | 736 (601–861) | 200 | 44.6% (39.4%–49.5%) | 42.3% | 495 |

![latency vs interruptions](eval_ft_ami_headset_bobsim.png)
