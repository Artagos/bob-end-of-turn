# Evaluation: `data/fusion/manifest_ami_array.parquet`, split `test`

10175 examples, 25.1% shifts. Holds with known pause_ms: 7617/7617 (0 excluded from interruption rates).

Dropped 1248 examples whose clip contains the next speaker (`--drop-leak`). Brackets: 95% bootstrap interval, 1000 resamples of whole speakers; test has 16 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| fu_audio_lr | 100.0% | 0.609 (0.580–0.644) | 0.577 | 0.400 | 0.187 | 0.197 | val |
| fu_audio_lgbm | 100.0% | 0.619 (0.600–0.644) | 0.585 | 0.425 | 0.186 | 0.175 | val |
| smartturn_v3 | 100.0% | 0.590 (0.568–0.612) | 0.574 | 0.430 | 0.324 | 0.034 | val |
| fu_mfull_text_lr | 100.0% | 0.764 (0.730–0.801) | 0.696 | 0.536 | 0.164 | 0.219 | val |
| fu_manualw_text_lr | 100.0% | 0.740 (0.707–0.778) | 0.683 | 0.520 | 0.158 | 0.184 | val |
| fu_mfull_text_lr-asrtest | 100.0% | 0.572 (0.544–0.613) | 0.555 | 0.352 | 0.188 | 0.232 | val |
| fu_asr_text_lr | 100.0% | 0.593 (0.566–0.630) | 0.566 | 0.373 | 0.189 | 0.196 | val |
| fu_asrp_text_lr | 100.0% | 0.628 (0.601–0.664) | 0.586 | 0.406 | 0.185 | 0.210 | val |
| fu_audio_asrp_lr | 100.0% | 0.656 (0.633–0.690) | 0.613 | 0.444 | 0.182 | 0.193 | val |
| fu_late_audio_asrp | 100.0% | 0.654 (0.629–0.690) | 0.614 | 0.448 | 0.182 | 0.293 | val |
| fu_audio_asrp_st_lr | 100.0% | 0.662 (0.641–0.692) | 0.606 | 0.426 | 0.182 | 0.218 | val |
| fu_late_audio_asrp_st | 100.0% | 0.662 (0.641–0.692) | 0.618 | 0.453 | 0.181 | 0.290 | val |
| smartturn_ft_main_s0 | 100.0% | 0.740 (0.711–0.776) | 0.684 | 0.520 | 0.174 | 0.293 | val |
| fu_late_audio_ft | 100.0% | 0.740 (0.711–0.776) | 0.682 | 0.517 | 0.169 | 0.301 | val |
| fu_late_audio_asrp_ft | 100.0% | 0.741 (0.713–0.777) | 0.687 | 0.521 | 0.169 | 0.290 | val |
| fu_late_audio_asrp_st_ft | 100.0% | 0.741 (0.713–0.777) | 0.687 | 0.522 | 0.169 | 0.284 | val |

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
| fu_asr_text_lr | 700 | 0.595 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.2%) | 0.1% | 699 |
| fu_asrp_text_lr | 700 | 0.892 | same interruptions as 700 ms | 699 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_lr | 700 | 0.895 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_st_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_lgbm | 700 | 0.475 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp | 700 | 0.965 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_ft | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_st | 700 | 0.945 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_st_ft | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_ft | 700 | 0.837 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_manualw_text_lr | 700 | 0.848 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_mfull_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_mfull_text_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s0 | 700 | 0.959 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_v3 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_asr_text_lr | 1500 | 0.203 | same interruptions as 700 ms | 984 (919–1044) | 1500 | 31.2% (25.8%–35.8%) | 27.0% | 662 |
| fu_asrp_text_lr | 1500 | 0.228 | same interruptions as 700 ms | 948 (903–989) | 1500 | 30.8% (25.9%–34.9%) | 26.8% | 667 |
| fu_audio_asrp_lr | 1500 | 0.226 | same interruptions as 700 ms | 874 (811–929) | 1500 | 30.8% (25.5%–35.1%) | 27.0% | 668 |
| fu_audio_asrp_st_lr | 1500 | 0.226 | same interruptions as 700 ms | 872 (824–918) | 1500 | 31.1% (26.1%–35.2%) | 27.3% | 663 |
| fu_audio_lgbm | 1500 | 0.221 | same interruptions as 700 ms | 942 (888–994) | 1500 | 31.7% (26.6%–35.9%) | 27.4% | 655 |
| fu_audio_lr | 1500 | 0.213 | same interruptions as 700 ms | 937 (842–1023) | 1500 | 32.4% (26.0%–38.4%) | 28.5% | 643 |
| fu_late_audio_asrp | 1500 | 0.351 | same interruptions as 700 ms | 878 (811–934) | 1500 | 31.1% (26.0%–35.5%) | 27.1% | 663 |
| fu_late_audio_asrp_ft | 1500 | 0.368 | same interruptions as 700 ms | 639 (569–700) | 200 | 33.8% (26.4%–40.2%) | 30.3% | 624 |
| fu_late_audio_asrp_st | 1500 | 0.361 | same interruptions as 700 ms | 889 (841–943) | 1500 | 30.2% (25.5%–34.1%) | 26.1% | 677 |
| fu_late_audio_asrp_st_ft | 1500 | 0.368 | same interruptions as 700 ms | 641 (572–701) | 200 | 33.6% (26.3%–40.1%) | 30.2% | 625 |
| fu_late_audio_ft | 1500 | 0.385 | same interruptions as 700 ms | 642 (556–725) | 200 | 33.4% (25.7%–41.4%) | 29.9% | 629 |
| fu_manualw_text_lr | 1500 | 0.193 | same interruptions as 700 ms | 675 (619–731) | 200 | 30.6% (26.9%–33.5%) | 26.4% | 671 |
| fu_mfull_text_lr | 1500 | 0.230 | same interruptions as 700 ms | 652 (599–696) | 200 | 30.5% (26.8%–33.8%) | 26.3% | 673 |
| fu_mfull_text_lr-asrtest | 1500 | 0.235 | same interruptions as 700 ms | 1013 (949–1072) | 1500 | 30.9% (24.6%–36.4%) | 26.6% | 666 |
| smartturn_ft_main_s0 | 1500 | 0.382 | same interruptions as 700 ms | 630 (543–714) | 200 | 34.1% (26.2%–42.1%) | 30.6% | 619 |
| smartturn_v3 | 1500 | 0.772 | same interruptions as 700 ms | 1048 (993–1107) | 1500 | 32.2% (28.4%–36.4%) | 27.8% | 647 |
| fu_asr_text_lr | 1500 | 0.171 | same latency as 700 ms | 727 (661–788) | 200 | 48.5% (41.9%–54.1%) | 46.2% | 460 |
| fu_asrp_text_lr | 1500 | 0.201 | same latency as 700 ms | 772 (722–815) | 200 | 41.7% (35.5%–47.0%) | 39.0% | 525 |
| fu_audio_asrp_lr | 1500 | 0.196 | same latency as 700 ms | 697 (640–742) | 200 | 41.5% (35.2%–46.9%) | 38.9% | 526 |
| fu_audio_asrp_st_lr | 1500 | 0.199 | same latency as 700 ms | 722 (673–773) | 200 | 39.5% (33.8%–44.1%) | 36.6% | 548 |
| fu_audio_lgbm | 1500 | 0.178 | same latency as 700 ms | 651 (599–708) | 200 | 50.5% (44.4%–55.7%) | 48.5% | 443 |
| fu_audio_lr | 1500 | 0.177 | same latency as 700 ms | 629 (544–710) | 200 | 52.8% (45.2%–59.3%) | 51.4% | 425 |
| fu_late_audio_asrp | 1500 | 0.305 | same latency as 700 ms | 688 (633–736) | 200 | 42.7% (36.2%–48.0%) | 40.0% | 514 |
| fu_late_audio_asrp_ft | 1500 | 0.355 | same latency as 700 ms | 605 (535–666) | 200 | 35.3% (27.6%–42.1%) | 32.1% | 600 |
| fu_late_audio_asrp_st | 1500 | 0.321 | same latency as 700 ms | 739 (691–793) | 200 | 39.0% (33.3%–43.8%) | 35.9% | 554 |
| fu_late_audio_asrp_st_ft | 1500 | 0.352 | same latency as 700 ms | 598 (529–659) | 200 | 35.7% (27.9%–42.5%) | 32.5% | 595 |
| fu_late_audio_ft | 1500 | 0.350 | same latency as 700 ms | 567 (490–640) | 200 | 38.5% (30.0%–46.8%) | 35.4% | 560 |
| fu_manualw_text_lr | 1500 | 0.187 | same latency as 700 ms | 662 (605–719) | 200 | 31.8% (28.0%–34.8%) | 27.8% | 653 |
| fu_mfull_text_lr | 1500 | 0.234 | same latency as 700 ms | 667 (612–712) | 200 | 29.4% (25.8%–32.7%) | 25.1% | 688 |
| fu_mfull_text_lr-asrtest | 1500 | 0.199 | same latency as 700 ms | 737 (653–814) | 200 | 51.5% (42.6%–59.4%) | 49.2% | 436 |
| smartturn_ft_main_s0 | 1500 | 0.344 | same latency as 700 ms | 575 (496–650) | 200 | 37.6% (29.4%–45.8%) | 34.4% | 571 |
| smartturn_v3 | 1500 | 0.280 | same latency as 700 ms | 722 (672–786) | 200 | 50.3% (45.1%–55.7%) | 48.0% | 445 |

![latency vs interruptions](eval_fusion_ami_array.png)
