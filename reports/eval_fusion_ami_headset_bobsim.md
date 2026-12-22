# Evaluation: `data/fusion/manifest_ami_headset_bobsim.parquet`, split `test`

10175 examples, 25.1% shifts. Holds with known pause_ms: 7617/7617 (0 excluded from interruption rates).

Dropped 1248 examples whose clip contains the next speaker (`--drop-leak`). Brackets: 95% bootstrap interval, 1000 resamples of whole speakers; test has 16 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| fu_audio_lr | 100.0% | 0.687 (0.650–0.720) | 0.637 | 0.466 | 0.178 | 0.200 | val |
| fu_audio_lgbm | 100.0% | 0.703 (0.672–0.733) | 0.648 | 0.481 | 0.172 | 0.182 | val |
| smartturn_v3 | 100.0% | 0.586 (0.554–0.612) | 0.564 | 0.408 | 0.355 | 0.339 | val |
| fu_mfull_text_lr | 100.0% | 0.764 (0.730–0.801) | 0.696 | 0.536 | 0.164 | 0.219 | val |
| fu_manualw_text_lr | 100.0% | 0.740 (0.707–0.778) | 0.683 | 0.520 | 0.158 | 0.184 | val |
| fu_mfull_text_lr-asrtest | 100.0% | 0.639 (0.615–0.670) | 0.606 | 0.430 | 0.181 | 0.237 | val |
| fu_asr_text_lr | 100.0% | 0.645 (0.622–0.674) | 0.608 | 0.434 | 0.180 | 0.193 | val |
| fu_asrp_text_lr | 100.0% | 0.671 (0.651–0.697) | 0.625 | 0.451 | 0.181 | 0.203 | val |
| fu_audio_asrp_lr | 100.0% | 0.706 (0.679–0.734) | 0.653 | 0.486 | 0.181 | 0.192 | val |
| fu_late_audio_asrp | 100.0% | 0.721 (0.695–0.748) | 0.668 | 0.503 | 0.169 | 0.303 | val |
| fu_audio_asrp_st_lr | 100.0% | 0.713 (0.687–0.742) | 0.653 | 0.487 | 0.174 | 0.182 | val |
| fu_late_audio_asrp_st | 100.0% | 0.725 (0.698–0.755) | 0.662 | 0.496 | 0.168 | 0.294 | val |
| smartturn_ft_main_s0 | 100.0% | 0.770 (0.736–0.804) | 0.691 | 0.526 | 0.167 | 0.264 | val |
| fu_late_audio_ft | 100.0% | 0.771 (0.739–0.804) | 0.681 | 0.514 | 0.159 | 0.239 | val |
| fu_late_audio_asrp_ft | 100.0% | 0.773 (0.743–0.805) | 0.693 | 0.526 | 0.158 | 0.253 | val |
| fu_late_audio_asrp_st_ft | 100.0% | 0.772 (0.742–0.804) | 0.687 | 0.520 | 0.159 | 0.242 | val |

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
| fu_asr_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_asrp_text_lr | 700 | 0.509 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_lr | 700 | 0.552 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_st_lr | 700 | 0.769 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_lgbm | 700 | 0.731 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_lr | 700 | 0.838 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp | 700 | 0.809 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_ft | 700 | 0.827 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_st | 700 | 0.808 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_st_ft | 700 | 0.828 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_ft | 700 | 0.815 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_manualw_text_lr | 700 | 0.848 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_mfull_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_mfull_text_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s0 | 700 | 0.956 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_v3 | 700 | 0.989 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_asr_text_lr | 1500 | 0.219 | same interruptions as 700 ms | 867 (820–908) | 1500 | 31.2% (27.5%–34.3%) | 26.7% | 662 |
| fu_asrp_text_lr | 1500 | 0.210 | same interruptions as 700 ms | 814 (784–844) | 200 | 32.2% (28.0%–35.4%) | 27.9% | 646 |
| fu_audio_asrp_lr | 1500 | 0.201 | same interruptions as 700 ms | 759 (726–786) | 200 | 31.6% (27.7%–35.5%) | 27.3% | 656 |
| fu_audio_asrp_st_lr | 1500 | 0.212 | same interruptions as 700 ms | 754 (723–782) | 200 | 31.6% (27.4%–35.6%) | 27.3% | 656 |
| fu_audio_lgbm | 1500 | 0.224 | same interruptions as 700 ms | 792 (744–826) | 200 | 30.4% (26.6%–35.0%) | 25.9% | 673 |
| fu_audio_lr | 1500 | 0.215 | same interruptions as 700 ms | 831 (787–864) | 200 | 30.3% (26.1%–35.1%) | 25.7% | 675 |
| fu_late_audio_asrp | 1500 | 0.345 | same interruptions as 700 ms | 740 (698–774) | 200 | 29.9% (26.3%–33.7%) | 25.4% | 682 |
| fu_late_audio_asrp_ft | 1500 | 0.350 | same interruptions as 700 ms | 610 (539–669) | 200 | 32.3% (26.8%–38.7%) | 28.4% | 645 |
| fu_late_audio_asrp_st | 1500 | 0.348 | same interruptions as 700 ms | 731 (690–768) | 200 | 30.5% (26.6%–34.6%) | 26.2% | 673 |
| fu_late_audio_asrp_st_ft | 1500 | 0.351 | same interruptions as 700 ms | 608 (539–667) | 200 | 32.3% (26.7%–38.8%) | 28.4% | 645 |
| fu_late_audio_ft | 1500 | 0.360 | same interruptions as 700 ms | 624 (552–690) | 200 | 31.9% (26.0%–39.1%) | 27.9% | 651 |
| fu_manualw_text_lr | 1500 | 0.193 | same interruptions as 700 ms | 675 (619–731) | 200 | 30.6% (26.9%–33.5%) | 26.4% | 671 |
| fu_mfull_text_lr | 1500 | 0.230 | same interruptions as 700 ms | 652 (599–696) | 200 | 30.5% (26.8%–33.8%) | 26.3% | 673 |
| fu_mfull_text_lr-asrtest | 1500 | 0.247 | same interruptions as 700 ms | 903 (865–942) | 1500 | 30.6% (26.4%–34.1%) | 26.2% | 670 |
| smartturn_ft_main_s0 | 1500 | 0.397 | same interruptions as 700 ms | 613 (530–687) | 200 | 32.9% (26.1%–41.6%) | 29.1% | 636 |
| smartturn_v3 | 1500 | 0.873 | same interruptions as 700 ms | 1038 (976–1093) | 1500 | 32.0% (28.5%–35.6%) | 27.4% | 650 |
| fu_asr_text_lr | 1500 | 0.184 | same latency as 700 ms | 717 (675–759) | 200 | 42.2% (37.5%–46.1%) | 39.0% | 519 |
| fu_asrp_text_lr | 1500 | 0.194 | same latency as 700 ms | 696 (665–729) | 200 | 40.0% (35.2%–43.8%) | 36.7% | 543 |
| fu_audio_asrp_lr | 1500 | 0.193 | same latency as 700 ms | 670 (645–694) | 200 | 36.9% (32.7%–40.8%) | 33.2% | 581 |
| fu_audio_asrp_st_lr | 1500 | 0.196 | same latency as 700 ms | 658 (632–681) | 200 | 37.0% (32.6%–41.1%) | 33.4% | 579 |
| fu_audio_lgbm | 1500 | 0.184 | same latency as 700 ms | 645 (604–674) | 200 | 39.6% (34.8%–45.3%) | 36.0% | 547 |
| fu_audio_lr | 1500 | 0.185 | same latency as 700 ms | 631 (595–661) | 200 | 42.0% (37.0%–47.6%) | 38.9% | 521 |
| fu_late_audio_asrp | 1500 | 0.315 | same latency as 700 ms | 657 (620–689) | 200 | 34.8% (30.6%–38.9%) | 30.9% | 608 |
| fu_late_audio_asrp_ft | 1500 | 0.337 | same latency as 700 ms | 581 (516–641) | 200 | 34.1% (28.3%–40.7%) | 30.4% | 619 |
| fu_late_audio_asrp_st | 1500 | 0.320 | same latency as 700 ms | 657 (615–695) | 200 | 34.8% (30.5%–39.1%) | 31.1% | 608 |
| fu_late_audio_asrp_st_ft | 1500 | 0.341 | same latency as 700 ms | 594 (527–653) | 200 | 33.6% (27.9%–40.2%) | 29.9% | 627 |
| fu_late_audio_ft | 1500 | 0.331 | same latency as 700 ms | 567 (495–630) | 200 | 36.2% (29.3%–44.3%) | 32.7% | 590 |
| fu_manualw_text_lr | 1500 | 0.187 | same latency as 700 ms | 662 (605–719) | 200 | 31.8% (28.0%–34.8%) | 27.8% | 653 |
| fu_mfull_text_lr | 1500 | 0.234 | same latency as 700 ms | 667 (612–712) | 200 | 29.4% (25.8%–32.7%) | 25.1% | 688 |
| fu_mfull_text_lr-asrtest | 1500 | 0.225 | same latency as 700 ms | 723 (680–764) | 200 | 42.6% (37.1%–46.9%) | 39.3% | 516 |
| smartturn_ft_main_s0 | 1500 | 0.353 | same latency as 700 ms | 566 (483–638) | 200 | 36.3% (29.1%–45.2%) | 32.9% | 588 |
| smartturn_v3 | 1500 | 0.455 | same latency as 700 ms | 699 (640–756) | 200 | 51.8% (47.1%–57.0%) | 49.3% | 433 |

![latency vs interruptions](eval_fusion_ami_headset_bobsim.png)
