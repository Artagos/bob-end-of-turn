# Evaluation: `data/fusion/manifest_ami_headset.parquet`, split `test`

10175 examples, 25.1% shifts. Holds with known pause_ms: 7617/7617 (0 excluded from interruption rates).

Dropped 1248 examples whose clip contains the next speaker (`--drop-leak`). Brackets: 95% bootstrap interval, 1000 resamples of whole speakers; test has 16 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| fu_audio_lr | 100.0% | 0.707 (0.669–0.741) | 0.662 | 0.496 | 0.173 | 0.190 | val |
| fu_audio_lgbm | 100.0% | 0.720 (0.686–0.752) | 0.663 | 0.498 | 0.181 | 0.186 | val |
| smartturn_v3 | 100.0% | 0.623 (0.598–0.652) | 0.599 | 0.441 | 0.292 | 0.051 | val |
| fu_mfull_text_lr | 100.0% | 0.764 (0.730–0.801) | 0.696 | 0.536 | 0.164 | 0.219 | val |
| fu_manualw_text_lr | 100.0% | 0.740 (0.707–0.778) | 0.683 | 0.520 | 0.158 | 0.184 | val |
| fu_mfull_text_lr-asrtest | 100.0% | 0.649 (0.620–0.685) | 0.609 | 0.426 | 0.179 | 0.237 | val |
| fu_asr_text_lr | 100.0% | 0.654 (0.626–0.688) | 0.610 | 0.431 | 0.179 | 0.205 | val |
| fu_asrp_text_lr | 100.0% | 0.675 (0.651–0.704) | 0.630 | 0.456 | 0.177 | 0.219 | val |
| fu_audio_asrp_lr | 100.0% | 0.725 (0.700–0.749) | 0.673 | 0.509 | 0.169 | 0.179 | val |
| fu_late_audio_asrp | 100.0% | 0.734 (0.705–0.760) | 0.676 | 0.511 | 0.166 | 0.265 | val |
| fu_audio_asrp_st_lr | 100.0% | 0.732 (0.704–0.761) | 0.673 | 0.509 | 0.167 | 0.184 | val |
| fu_late_audio_asrp_st | 100.0% | 0.742 (0.714–0.772) | 0.679 | 0.516 | 0.165 | 0.315 | val |
| smartturn_ft_main_s0 | 100.0% | 0.791 (0.764–0.826) | 0.718 | 0.557 | 0.159 | 0.252 | val |
| fu_late_audio_ft | 100.0% | 0.796 (0.767–0.829) | 0.721 | 0.559 | 0.153 | 0.279 | val |
| fu_late_audio_asrp_ft | 100.0% | 0.796 (0.768–0.829) | 0.724 | 0.563 | 0.153 | 0.288 | val |
| fu_late_audio_asrp_st_ft | 100.0% | 0.795 (0.767–0.828) | 0.722 | 0.561 | 0.153 | 0.289 | val |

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
| fu_asr_text_lr | 700 | 0.833 | same interruptions as 700 ms | 698 (696–699) | 700 | 28.7% (25.7%–32.1%) | 0.1% | 700 |
| fu_asrp_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_st_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_lr | 700 | 0.860 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp | 700 | 0.962 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_ft | 700 | 0.872 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_st | 700 | 0.954 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_st_ft | 700 | 0.874 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_ft | 700 | 0.863 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_manualw_text_lr | 700 | 0.848 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_mfull_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_mfull_text_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s0 | 700 | 0.957 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_v3 | 700 | 0.988 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.2%) | 0.1% | 699 |
| fu_asr_text_lr | 1500 | 0.217 | same interruptions as 700 ms | 862 (812–909) | 1500 | 31.1% (26.0%–35.5%) | 26.7% | 663 |
| fu_asrp_text_lr | 1500 | 0.228 | same interruptions as 700 ms | 811 (765–852) | 200 | 31.6% (26.6%–35.5%) | 27.7% | 656 |
| fu_audio_asrp_lr | 1500 | 0.211 | same interruptions as 700 ms | 709 (658–762) | 200 | 31.0% (26.7%–34.6%) | 27.0% | 665 |
| fu_audio_asrp_st_lr | 1500 | 0.210 | same interruptions as 700 ms | 674 (618–743) | 200 | 32.3% (28.3%–35.5%) | 28.4% | 645 |
| fu_audio_lgbm | 1500 | 0.195 | same interruptions as 700 ms | 707 (650–769) | 200 | 32.4% (29.0%–35.4%) | 28.4% | 644 |
| fu_audio_lr | 1500 | 0.210 | same interruptions as 700 ms | 750 (685–814) | 200 | 30.1% (25.9%–33.9%) | 25.7% | 678 |
| fu_late_audio_asrp | 1500 | 0.326 | same interruptions as 700 ms | 687 (631–749) | 200 | 31.5% (28.1%–34.5%) | 27.5% | 657 |
| fu_late_audio_asrp_ft | 1500 | 0.316 | same interruptions as 700 ms | 514 (443–582) | 200 | 34.1% (28.4%–40.0%) | 30.6% | 619 |
| fu_late_audio_asrp_st | 1500 | 0.326 | same interruptions as 700 ms | 655 (599–721) | 200 | 33.1% (29.3%–35.9%) | 29.4% | 633 |
| fu_late_audio_asrp_st_ft | 1500 | 0.316 | same interruptions as 700 ms | 514 (441–580) | 200 | 34.3% (28.6%–40.1%) | 30.7% | 616 |
| fu_late_audio_ft | 1500 | 0.323 | same interruptions as 700 ms | 524 (448–592) | 200 | 33.8% (27.8%–40.0%) | 30.1% | 624 |
| fu_manualw_text_lr | 1500 | 0.193 | same interruptions as 700 ms | 675 (619–731) | 200 | 30.6% (26.9%–33.5%) | 26.4% | 671 |
| fu_mfull_text_lr | 1500 | 0.230 | same interruptions as 700 ms | 652 (599–696) | 200 | 30.5% (26.8%–33.8%) | 26.3% | 673 |
| fu_mfull_text_lr-asrtest | 1500 | 0.237 | same interruptions as 700 ms | 866 (811–920) | 1500 | 31.3% (26.1%–35.7%) | 26.9% | 660 |
| smartturn_ft_main_s0 | 1500 | 0.281 | same interruptions as 700 ms | 512 (436–580) | 200 | 35.2% (29.1%–41.9%) | 31.7% | 602 |
| smartturn_v3 | 1500 | 0.480 | same interruptions as 700 ms | 941 (853–1035) | 1500 | 34.4% (29.1%–38.5%) | 30.4% | 614 |
| fu_asr_text_lr | 1500 | 0.184 | same latency as 700 ms | 724 (671–772) | 200 | 41.4% (35.0%–46.5%) | 38.2% | 528 |
| fu_asrp_text_lr | 1500 | 0.187 | same latency as 700 ms | 670 (627–707) | 200 | 41.5% (35.8%–45.9%) | 38.7% | 527 |
| fu_audio_asrp_lr | 1500 | 0.199 | same latency as 700 ms | 668 (621–718) | 200 | 33.1% (28.6%–36.7%) | 29.3% | 634 |
| fu_audio_asrp_st_lr | 1500 | 0.210 | same latency as 700 ms | 674 (618–743) | 200 | 32.3% (28.3%–35.5%) | 28.4% | 645 |
| fu_audio_lgbm | 1500 | 0.190 | same latency as 700 ms | 643 (590–706) | 200 | 36.7% (32.9%–40.2%) | 33.1% | 583 |
| fu_audio_lr | 1500 | 0.196 | same latency as 700 ms | 696 (634–758) | 200 | 33.3% (28.6%–37.3%) | 29.4% | 631 |
| fu_late_audio_asrp | 1500 | 0.312 | same latency as 700 ms | 652 (598–711) | 200 | 33.4% (29.6%–36.4%) | 29.6% | 629 |
| fu_late_audio_asrp_ft | 1500 | 0.384 | same latency as 700 ms | 614 (533–688) | 200 | 28.4% (23.7%–33.3%) | 24.2% | 705 |
| fu_late_audio_asrp_st | 1500 | 0.328 | same latency as 700 ms | 663 (607–730) | 200 | 32.7% (29.0%–35.5%) | 28.9% | 639 |
| fu_late_audio_asrp_st_ft | 1500 | 0.384 | same latency as 700 ms | 615 (532–691) | 200 | 28.4% (23.7%–33.4%) | 24.2% | 704 |
| fu_late_audio_ft | 1500 | 0.387 | same latency as 700 ms | 608 (519–686) | 200 | 28.5% (23.6%–33.8%) | 24.3% | 703 |
| fu_manualw_text_lr | 1500 | 0.187 | same latency as 700 ms | 662 (605–719) | 200 | 31.8% (28.0%–34.8%) | 27.8% | 653 |
| fu_mfull_text_lr | 1500 | 0.234 | same latency as 700 ms | 667 (612–712) | 200 | 29.4% (25.8%–32.7%) | 25.1% | 688 |
| fu_mfull_text_lr-asrtest | 1500 | 0.212 | same latency as 700 ms | 707 (648–759) | 200 | 44.1% (37.2%–49.7%) | 41.1% | 499 |
| smartturn_ft_main_s0 | 1500 | 0.389 | same latency as 700 ms | 609 (517–690) | 200 | 29.0% (23.7%–34.7%) | 24.7% | 695 |
| smartturn_v3 | 1500 | 0.140 | same latency as 700 ms | 715 (631–805) | 200 | 45.4% (39.5%–50.1%) | 42.9% | 488 |

![latency vs interruptions](eval_fusion_ami_headset.png)
