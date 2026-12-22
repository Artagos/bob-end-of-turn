# Evaluation: `data/manifests/ami_headset_bobsim.parquet`, split `test`

10175 examples, 25.1% shifts. Holds with known pause_ms: 7617/7617 (0 excluded from interruption rates).

Dropped 1513 examples whose clip contains the next speaker (`--drop-leak`). Brackets: 95% bootstrap interval, 1000 resamples of whole speakers; test has 16 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| fu_asrp_text_lr | 100.0% | 0.671 (0.651–0.697) | 0.625 | 0.451 | 0.181 | 0.203 | val |
| fu_asrp_text_meta_lr | 100.0% | 0.680 (0.659–0.707) | 0.630 | 0.462 | 0.184 | 0.186 | val |
| fu_asr_text_lr | 100.0% | 0.645 (0.622–0.674) | 0.608 | 0.434 | 0.180 | 0.193 | val |
| fu_audio_asr_lgbm | 100.0% | 0.705 (0.676–0.737) | 0.653 | 0.486 | 0.171 | 0.191 | val |
| fu_audio_asr_lr | 100.0% | 0.688 (0.657–0.719) | 0.642 | 0.474 | 0.178 | 0.191 | val |
| fu_audio_asrp_lgbm | 100.0% | 0.721 (0.697–0.747) | 0.668 | 0.503 | 0.169 | 0.192 | val |
| fu_audio_asrp_lr | 100.0% | 0.706 (0.679–0.734) | 0.653 | 0.486 | 0.181 | 0.192 | val |
| fu_audio_asrp_st_lgbm | 100.0% | 0.729 (0.706–0.756) | 0.668 | 0.503 | 0.166 | 0.212 | val |
| fu_audio_asrp_st_lr | 100.0% | 0.713 (0.687–0.742) | 0.653 | 0.487 | 0.174 | 0.182 | val |
| fu_audio_asrp_st_meta_lr | 100.0% | 0.715 (0.687–0.743) | 0.654 | 0.488 | 0.174 | 0.175 | val |
| fu_audio_asr_st_lr | 100.0% | 0.704 (0.673–0.737) | 0.647 | 0.480 | 0.172 | 0.188 | val |
| fu_audio_lgbm | 100.0% | 0.703 (0.672–0.733) | 0.648 | 0.481 | 0.172 | 0.182 | val |
| fu_audio_lr | 100.0% | 0.687 (0.650–0.720) | 0.637 | 0.466 | 0.178 | 0.200 | val |
| fu_audio_manual_lgbm | 100.0% | 0.772 (0.740–0.807) | 0.708 | 0.548 | 0.154 | 0.190 | val |
| fu_audio_manual_lgbm-asrtest | 100.0% | 0.660 (0.633–0.694) | 0.614 | 0.447 | 0.177 | 0.195 | val |
| fu_audio_manual_lr | 100.0% | 0.768 (0.732–0.807) | 0.699 | 0.538 | 0.155 | 0.186 | val |
| fu_audio_manual_lr-asrtest | 100.0% | 0.665 (0.634–0.698) | 0.623 | 0.452 | 0.176 | 0.226 | val |
| fu_audio_manualw_lr | 100.0% | 0.749 (0.711–0.790) | 0.683 | 0.521 | 0.158 | 0.167 | val |
| fu_audio_manualw_lr-asrtest | 100.0% | 0.749 (0.711–0.790) | 0.683 | 0.521 | 0.158 | 0.167 | val |
| fu_audio_mfull_lgbm | 100.0% | 0.772 (0.740–0.807) | 0.708 | 0.548 | 0.154 | 0.190 | val |
| fu_audio_mfull_lgbm-asrtest | 100.0% | 0.660 (0.633–0.694) | 0.614 | 0.447 | 0.177 | 0.195 | val |
| fu_audio_mfull_lr | 100.0% | 0.768 (0.732–0.807) | 0.699 | 0.538 | 0.155 | 0.186 | val |
| fu_audio_mfull_lr-asrtest | 100.0% | 0.665 (0.634–0.698) | 0.623 | 0.452 | 0.176 | 0.226 | val |
| fu_audio_st_lgbm | 100.0% | 0.714 (0.688–0.744) | 0.662 | 0.496 | 0.169 | 0.190 | val |
| fu_audio_st_lr | 100.0% | 0.700 (0.666–0.736) | 0.646 | 0.477 | 0.174 | 0.202 | val |
| fu_late_asrp_ft | 100.0% | 0.772 (0.741–0.805) | 0.693 | 0.526 | 0.159 | 0.262 | val |
| fu_late_audio_asr | 100.0% | 0.706 (0.677–0.737) | 0.654 | 0.486 | 0.172 | 0.317 | val |
| fu_late_audio_asrp | 100.0% | 0.721 (0.695–0.748) | 0.668 | 0.503 | 0.169 | 0.303 | val |
| fu_late_audio_asrp_ft | 100.0% | 0.773 (0.743–0.805) | 0.693 | 0.526 | 0.158 | 0.253 | val |
| fu_late_audio_asrp_st | 100.0% | 0.725 (0.698–0.755) | 0.662 | 0.496 | 0.168 | 0.294 | val |
| fu_late_audio_asrp_st_ft | 100.0% | 0.772 (0.742–0.804) | 0.687 | 0.520 | 0.159 | 0.242 | val |
| fu_late_audio_ft | 100.0% | 0.771 (0.739–0.804) | 0.681 | 0.514 | 0.159 | 0.239 | val |
| fu_late_audio_st | 100.0% | 0.708 (0.677–0.739) | 0.647 | 0.476 | 0.171 | 0.343 | val |
| fu_manual_text_lr | 100.0% | 0.764 (0.730–0.801) | 0.696 | 0.536 | 0.164 | 0.219 | val |
| fu_manual_text_lr-asrtest | 100.0% | 0.639 (0.615–0.670) | 0.606 | 0.430 | 0.181 | 0.237 | val |
| fu_manualw_text_lr | 100.0% | 0.740 (0.707–0.778) | 0.683 | 0.520 | 0.158 | 0.184 | val |
| fu_mfull_text_lr | 100.0% | 0.764 (0.730–0.801) | 0.696 | 0.536 | 0.164 | 0.219 | val |
| fu_mfull_text_lr-asrtest | 100.0% | 0.639 (0.615–0.670) | 0.606 | 0.430 | 0.181 | 0.237 | val |
| lgbm-ami_headset | 100.0% | 0.646 (0.615–0.677) | 0.595 | 0.442 | 0.183 | 0.186 | val |
| lgbm_text-ami_headset | 100.0% | 0.742 (0.708–0.777) | 0.683 | 0.521 | 0.165 | 0.227 | val |
| lr-ami_headset | 100.0% | 0.676 (0.640–0.712) | 0.633 | 0.464 | 0.178 | 0.187 | val |
| lr_text-ami_headset | 100.0% | 0.748 (0.709–0.787) | 0.692 | 0.531 | 0.163 | 0.205 | val |
| rf-ami_headset | 100.0% | 0.677 (0.644–0.708) | 0.625 | 0.456 | 0.174 | 0.252 | val |
| smartturn_ft_amionly_s0 | 100.0% | 0.773 (0.739–0.809) | 0.699 | 0.537 | 0.181 | 0.387 | val |
| smartturn_ft_amionly_s1 | 100.0% | 0.773 (0.744–0.806) | 0.698 | 0.532 | 0.239 | 0.443 | val |
| smartturn_ft_frozen_s0 | 100.0% | 0.754 (0.722–0.786) | 0.682 | 0.517 | 0.174 | 0.311 | val |
| smartturn_ft_main_s0 | 100.0% | 0.770 (0.736–0.804) | 0.691 | 0.526 | 0.167 | 0.264 | val |
| smartturn_ft_main_s1 | 100.0% | 0.749 (0.717–0.786) | 0.679 | 0.514 | 0.171 | 0.101 | val |
| smartturn_ft_n1000_s0 | 100.0% | 0.729 (0.694–0.765) | 0.658 | 0.493 | 0.220 | 0.351 | val |
| smartturn_ft_n1000_s1 | 100.0% | 0.712 (0.671–0.753) | 0.649 | 0.486 | 0.185 | 0.297 | val |
| smartturn_ft_n2000_s0 | 100.0% | 0.763 (0.725–0.801) | 0.690 | 0.526 | 0.164 | 0.187 | val |
| smartturn_ft_n2000_s1 | 100.0% | 0.763 (0.726–0.799) | 0.691 | 0.526 | 0.183 | 0.108 | val |
| smartturn_ft_n500_s0 | 100.0% | 0.727 (0.693–0.759) | 0.670 | 0.505 | 0.221 | 0.066 | val |
| smartturn_ft_n500_s1 | 100.0% | 0.721 (0.689–0.755) | 0.660 | 0.495 | 0.233 | 0.061 | val |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 100.0% | 0.749 (0.714–0.785) | 0.675 | 0.510 | 0.199 | 0.342 | val |
| smartturn_ft_whisper_amionly_s0 | 100.0% | 0.770 (0.738–0.805) | 0.700 | 0.537 | 0.191 | 0.329 | val |
| smartturn_ft_whisper_amionly_s1 | 100.0% | 0.772 (0.739–0.807) | 0.696 | 0.532 | 0.225 | 0.489 | val |
| smartturn_v3 | 100.0% | 0.586 (0.554–0.612) | 0.564 | 0.408 | 0.355 | 0.339 | val |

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
| fu_asrp_text_meta_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asr_lgbm | 700 | 0.704 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asr_lr | 700 | 0.656 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asr_st_lr | 700 | 0.844 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_lgbm | 700 | 0.678 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_lr | 700 | 0.552 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_st_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_st_lr | 700 | 0.769 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_st_meta_lr | 700 | 0.717 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_lgbm | 700 | 0.731 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_lr | 700 | 0.838 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manual_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manual_lgbm-asrtest | 700 | 0.759 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manual_lr | 700 | 0.836 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manual_lr-asrtest | 700 | 0.836 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manualw_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manualw_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_mfull_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_mfull_lgbm-asrtest | 700 | 0.759 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_mfull_lr | 700 | 0.836 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_mfull_lr-asrtest | 700 | 0.836 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_st_lgbm | 700 | 0.777 | same interruptions as 700 ms | 699 (698–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_st_lr | 700 | 0.836 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_asrp_ft | 700 | 0.828 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp | 700 | 0.809 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_ft | 700 | 0.827 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_st | 700 | 0.808 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_st_ft | 700 | 0.828 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_ft | 700 | 0.815 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_st | 700 | 0.784 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_manual_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_manual_text_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_manualw_text_lr | 700 | 0.848 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_mfull_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_mfull_text_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lgbm-ami_headset | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lgbm_text-ami_headset | 700 | 0.620 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lr-ami_headset | 700 | 0.871 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lr_text-ami_headset | 700 | 0.793 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| rf-ami_headset | 700 | 0.661 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_amionly_s0 | 700 | 0.960 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_amionly_s1 | 700 | 0.970 | same interruptions as 700 ms | 698 (697–699) | 700 | 28.7% (25.8%–32.1%) | 0.1% | 699 |
| smartturn_ft_frozen_s0 | 700 | 0.983 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s0 | 700 | 0.956 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s1 | 700 | 0.982 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n1000_s0 | 700 | 0.988 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n1000_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n2000_s0 | 700 | 0.972 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n2000_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n500_s0 | 700 | 0.988 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.1% | 700 |
| smartturn_ft_n500_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_s0 | 700 | 0.893 | same interruptions as 700 ms | 699 (698–700) | 700 | 28.7% (25.7%–32.1%) | 0.1% | 700 |
| smartturn_ft_whisper_amionly_s1 | 700 | 0.878 | same interruptions as 700 ms | 697 (695–699) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_v3 | 700 | 0.989 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_asr_text_lr | 1500 | 0.219 | same interruptions as 700 ms | 867 (820–908) | 1500 | 31.2% (27.5%–34.3%) | 26.7% | 662 |
| fu_asrp_text_lr | 1500 | 0.210 | same interruptions as 700 ms | 814 (784–844) | 200 | 32.2% (28.0%–35.4%) | 27.9% | 646 |
| fu_asrp_text_meta_lr | 1500 | 0.198 | same interruptions as 700 ms | 795 (733–852) | 200 | 31.8% (27.0%–36.3%) | 27.6% | 653 |
| fu_audio_asr_lgbm | 1500 | 0.219 | same interruptions as 700 ms | 772 (721–810) | 200 | 31.0% (27.3%–35.1%) | 26.7% | 665 |
| fu_audio_asr_lr | 1500 | 0.206 | same interruptions as 700 ms | 781 (737–821) | 200 | 31.7% (28.2%–35.7%) | 27.5% | 654 |
| fu_audio_asr_st_lr | 1500 | 0.216 | same interruptions as 700 ms | 765 (721–801) | 200 | 31.7% (28.3%–35.7%) | 27.5% | 654 |
| fu_audio_asrp_lgbm | 1500 | 0.220 | same interruptions as 700 ms | 742 (706–772) | 200 | 31.2% (27.8%–34.8%) | 27.0% | 661 |
| fu_audio_asrp_lr | 1500 | 0.201 | same interruptions as 700 ms | 759 (726–786) | 200 | 31.6% (27.7%–35.5%) | 27.3% | 656 |
| fu_audio_asrp_st_lgbm | 1500 | 0.218 | same interruptions as 700 ms | 716 (674–750) | 200 | 31.2% (27.4%–35.2%) | 27.0% | 661 |
| fu_audio_asrp_st_lr | 1500 | 0.212 | same interruptions as 700 ms | 754 (723–782) | 200 | 31.6% (27.4%–35.6%) | 27.3% | 656 |
| fu_audio_asrp_st_meta_lr | 1500 | 0.210 | same interruptions as 700 ms | 742 (697–783) | 200 | 31.3% (27.3%–35.6%) | 27.0% | 660 |
| fu_audio_lgbm | 1500 | 0.224 | same interruptions as 700 ms | 792 (744–826) | 200 | 30.4% (26.6%–35.0%) | 25.9% | 673 |
| fu_audio_lr | 1500 | 0.215 | same interruptions as 700 ms | 831 (787–864) | 200 | 30.3% (26.1%–35.1%) | 25.7% | 675 |
| fu_audio_manual_lgbm | 1500 | 0.201 | same interruptions as 700 ms | 599 (547–648) | 200 | 31.9% (27.2%–35.7%) | 28.0% | 651 |
| fu_audio_manual_lgbm-asrtest | 1500 | 0.244 | same interruptions as 700 ms | 880 (827–936) | 1500 | 30.9% (26.1%–34.7%) | 26.6% | 666 |
| fu_audio_manual_lr | 1500 | 0.216 | same interruptions as 700 ms | 630 (569–687) | 200 | 31.3% (27.2%–35.0%) | 27.2% | 660 |
| fu_audio_manual_lr-asrtest | 1500 | 0.260 | same interruptions as 700 ms | 855 (799–912) | 1500 | 30.5% (26.5%–33.7%) | 26.1% | 672 |
| fu_audio_manualw_lr | 1500 | 0.187 | same interruptions as 700 ms | 675 (608–746) | 200 | 30.1% (26.4%–32.9%) | 25.8% | 679 |
| fu_audio_manualw_lr-asrtest | 1500 | 0.187 | same interruptions as 700 ms | 675 (608–746) | 200 | 30.1% (26.4%–32.9%) | 25.8% | 679 |
| fu_audio_mfull_lgbm | 1500 | 0.201 | same interruptions as 700 ms | 599 (547–648) | 200 | 31.9% (27.2%–35.7%) | 28.0% | 651 |
| fu_audio_mfull_lgbm-asrtest | 1500 | 0.244 | same interruptions as 700 ms | 880 (827–936) | 1500 | 30.9% (26.1%–34.7%) | 26.6% | 666 |
| fu_audio_mfull_lr | 1500 | 0.216 | same interruptions as 700 ms | 630 (569–687) | 200 | 31.3% (27.2%–35.0%) | 27.2% | 660 |
| fu_audio_mfull_lr-asrtest | 1500 | 0.260 | same interruptions as 700 ms | 855 (799–912) | 1500 | 30.5% (26.5%–33.7%) | 26.1% | 672 |
| fu_audio_st_lgbm | 1500 | 0.223 | same interruptions as 700 ms | 744 (698–781) | 200 | 31.1% (26.8%–36.2%) | 26.7% | 663 |
| fu_audio_st_lr | 1500 | 0.225 | same interruptions as 700 ms | 804 (754–842) | 200 | 30.2% (26.3%–34.7%) | 25.6% | 677 |
| fu_late_asrp_ft | 1500 | 0.355 | same interruptions as 700 ms | 604 (530–666) | 200 | 32.9% (27.0%–39.6%) | 29.1% | 637 |
| fu_late_audio_asr | 1500 | 0.340 | same interruptions as 700 ms | 759 (706–801) | 200 | 30.3% (26.8%–34.2%) | 25.9% | 675 |
| fu_late_audio_asrp | 1500 | 0.345 | same interruptions as 700 ms | 740 (698–774) | 200 | 29.9% (26.3%–33.7%) | 25.4% | 682 |
| fu_late_audio_asrp_ft | 1500 | 0.350 | same interruptions as 700 ms | 610 (539–669) | 200 | 32.3% (26.8%–38.7%) | 28.4% | 645 |
| fu_late_audio_asrp_st | 1500 | 0.348 | same interruptions as 700 ms | 731 (690–768) | 200 | 30.5% (26.6%–34.6%) | 26.2% | 673 |
| fu_late_audio_asrp_st_ft | 1500 | 0.351 | same interruptions as 700 ms | 608 (539–667) | 200 | 32.3% (26.7%–38.8%) | 28.4% | 645 |
| fu_late_audio_ft | 1500 | 0.360 | same interruptions as 700 ms | 624 (552–690) | 200 | 31.9% (26.0%–39.1%) | 27.9% | 651 |
| fu_late_audio_st | 1500 | 0.348 | same interruptions as 700 ms | 785 (741–821) | 200 | 30.6% (26.6%–35.1%) | 26.2% | 671 |
| fu_manual_text_lr | 1500 | 0.230 | same interruptions as 700 ms | 652 (599–696) | 200 | 30.5% (26.8%–33.8%) | 26.3% | 673 |
| fu_manual_text_lr-asrtest | 1500 | 0.247 | same interruptions as 700 ms | 903 (865–942) | 1500 | 30.6% (26.4%–34.1%) | 26.2% | 670 |
| fu_manualw_text_lr | 1500 | 0.193 | same interruptions as 700 ms | 675 (619–731) | 200 | 30.6% (26.9%–33.5%) | 26.4% | 671 |
| fu_mfull_text_lr | 1500 | 0.230 | same interruptions as 700 ms | 652 (599–696) | 200 | 30.5% (26.8%–33.8%) | 26.3% | 673 |
| fu_mfull_text_lr-asrtest | 1500 | 0.247 | same interruptions as 700 ms | 903 (865–942) | 1500 | 30.6% (26.4%–34.1%) | 26.2% | 670 |
| lgbm-ami_headset | 1500 | 0.230 | same interruptions as 700 ms | 945 (888–990) | 1500 | 31.6% (29.1%–33.9%) | 27.0% | 656 |
| lgbm_text-ami_headset | 1500 | 0.242 | same interruptions as 700 ms | 685 (627–733) | 200 | 30.9% (27.3%–34.4%) | 26.4% | 667 |
| lr-ami_headset | 1500 | 0.224 | same interruptions as 700 ms | 845 (785–909) | 200 | 30.3% (26.0%–33.8%) | 25.8% | 675 |
| lr_text-ami_headset | 1500 | 0.231 | same interruptions as 700 ms | 644 (578–710) | 200 | 31.8% (27.5%–35.3%) | 27.6% | 653 |
| rf-ami_headset | 1500 | 0.283 | same interruptions as 700 ms | 837 (783–885) | 200 | 32.5% (28.9%–36.1%) | 28.1% | 642 |
| smartturn_ft_amionly_s0 | 1500 | 0.422 | same interruptions as 700 ms | 581 (504–649) | 200 | 34.0% (27.0%–42.4%) | 30.3% | 619 |
| smartturn_ft_amionly_s1 | 1500 | 0.625 | same interruptions as 700 ms | 595 (526–659) | 200 | 33.0% (26.3%–41.0%) | 29.1% | 635 |
| smartturn_ft_frozen_s0 | 1500 | 0.407 | same interruptions as 700 ms | 636 (570–691) | 200 | 33.4% (27.9%–39.7%) | 29.4% | 629 |
| smartturn_ft_main_s0 | 1500 | 0.397 | same interruptions as 700 ms | 613 (530–687) | 200 | 32.9% (26.1%–41.6%) | 29.1% | 636 |
| smartturn_ft_main_s1 | 1500 | 0.157 | same interruptions as 700 ms | 603 (511–687) | 200 | 35.4% (27.5%–45.0%) | 31.8% | 599 |
| smartturn_ft_n1000_s0 | 1500 | 0.545 | same interruptions as 700 ms | 658 (541–765) | 200 | 34.9% (27.0%–46.0%) | 30.9% | 607 |
| smartturn_ft_n1000_s1 | 1500 | 0.465 | same interruptions as 700 ms | 705 (608–792) | 200 | 34.0% (27.0%–43.9%) | 29.7% | 620 |
| smartturn_ft_n2000_s0 | 1500 | 0.251 | same interruptions as 700 ms | 606 (523–679) | 200 | 34.1% (27.0%–44.1%) | 30.5% | 619 |
| smartturn_ft_n2000_s1 | 1500 | 0.212 | same interruptions as 700 ms | 594 (513–658) | 200 | 34.1% (27.1%–42.8%) | 30.4% | 619 |
| smartturn_ft_n500_s0 | 1500 | 0.261 | same interruptions as 700 ms | 675 (590–759) | 200 | 34.2% (27.4%–43.0%) | 30.5% | 617 |
| smartturn_ft_n500_s1 | 1500 | 0.274 | same interruptions as 700 ms | 727 (653–790) | 200 | 32.3% (28.0%–38.4%) | 28.5% | 645 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 1500 | 0.419 | same interruptions as 700 ms | 656 (579–723) | 200 | 33.2% (27.4%–40.5%) | 29.1% | 631 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.381 | same interruptions as 700 ms | 598 (522–664) | 200 | 33.0% (25.9%–41.4%) | 29.0% | 634 |
| smartturn_ft_whisper_amionly_s1 | 1500 | 0.562 | same interruptions as 700 ms | 560 (470–639) | 200 | 35.6% (27.7%–46.0%) | 32.1% | 596 |
| smartturn_v3 | 1500 | 0.873 | same interruptions as 700 ms | 1038 (976–1093) | 1500 | 32.0% (28.5%–35.6%) | 27.4% | 650 |
| fu_asr_text_lr | 1500 | 0.184 | same latency as 700 ms | 717 (675–759) | 200 | 42.2% (37.5%–46.1%) | 39.0% | 519 |
| fu_asrp_text_lr | 1500 | 0.194 | same latency as 700 ms | 696 (665–729) | 200 | 40.0% (35.2%–43.8%) | 36.7% | 543 |
| fu_asrp_text_meta_lr | 1500 | 0.190 | same latency as 700 ms | 713 (657–769) | 200 | 37.8% (32.5%–42.8%) | 34.3% | 569 |
| fu_audio_asr_lgbm | 1500 | 0.187 | same latency as 700 ms | 658 (612–695) | 200 | 37.6% (33.2%–42.3%) | 34.0% | 572 |
| fu_audio_asr_lr | 1500 | 0.188 | same latency as 700 ms | 649 (612–682) | 200 | 40.3% (36.3%–44.4%) | 37.0% | 539 |
| fu_audio_asr_st_lr | 1500 | 0.190 | same latency as 700 ms | 657 (619–690) | 200 | 39.0% (35.2%–43.0%) | 35.5% | 554 |
| fu_audio_asrp_lgbm | 1500 | 0.200 | same latency as 700 ms | 670 (640–695) | 200 | 34.9% (30.9%–38.5%) | 31.1% | 606 |
| fu_audio_asrp_lr | 1500 | 0.193 | same latency as 700 ms | 670 (645–694) | 200 | 36.9% (32.7%–40.8%) | 33.2% | 581 |
| fu_audio_asrp_st_lgbm | 1500 | 0.202 | same latency as 700 ms | 667 (627–699) | 200 | 34.3% (30.0%–38.3%) | 30.4% | 616 |
| fu_audio_asrp_st_lr | 1500 | 0.196 | same latency as 700 ms | 658 (632–681) | 200 | 37.0% (32.6%–41.1%) | 33.4% | 579 |
| fu_audio_asrp_st_meta_lr | 1500 | 0.195 | same latency as 700 ms | 661 (618–703) | 200 | 36.4% (32.0%–41.0%) | 32.7% | 587 |
| fu_audio_lgbm | 1500 | 0.184 | same latency as 700 ms | 645 (604–674) | 200 | 39.6% (34.8%–45.3%) | 36.0% | 547 |
| fu_audio_lr | 1500 | 0.185 | same latency as 700 ms | 631 (595–661) | 200 | 42.0% (37.0%–47.6%) | 38.9% | 521 |
| fu_audio_manual_lgbm | 1500 | 0.212 | same latency as 700 ms | 636 (582–688) | 200 | 30.0% (25.7%–33.6%) | 25.9% | 679 |
| fu_audio_manual_lgbm-asrtest | 1500 | 0.202 | same latency as 700 ms | 683 (627–740) | 200 | 43.3% (36.9%–47.9%) | 40.3% | 508 |
| fu_audio_manual_lr | 1500 | 0.232 | same latency as 700 ms | 655 (592–715) | 200 | 29.1% (25.4%–32.4%) | 24.7% | 693 |
| fu_audio_manual_lr-asrtest | 1500 | 0.224 | same latency as 700 ms | 706 (653–762) | 200 | 39.9% (35.1%–43.7%) | 36.7% | 544 |
| fu_audio_manualw_lr | 1500 | 0.177 | same latency as 700 ms | 651 (591–717) | 200 | 32.0% (28.1%–35.0%) | 28.0% | 649 |
| fu_audio_manualw_lr-asrtest | 1500 | 0.177 | same latency as 700 ms | 651 (591–717) | 200 | 32.0% (28.1%–35.0%) | 28.0% | 649 |
| fu_audio_mfull_lgbm | 1500 | 0.212 | same latency as 700 ms | 636 (582–688) | 200 | 30.0% (25.7%–33.6%) | 25.9% | 679 |
| fu_audio_mfull_lgbm-asrtest | 1500 | 0.202 | same latency as 700 ms | 683 (627–740) | 200 | 43.3% (36.9%–47.9%) | 40.3% | 508 |
| fu_audio_mfull_lr | 1500 | 0.232 | same latency as 700 ms | 655 (592–715) | 200 | 29.1% (25.4%–32.4%) | 24.7% | 693 |
| fu_audio_mfull_lr-asrtest | 1500 | 0.224 | same latency as 700 ms | 706 (653–762) | 200 | 39.9% (35.1%–43.7%) | 36.7% | 544 |
| fu_audio_st_lgbm | 1500 | 0.191 | same latency as 700 ms | 636 (591–671) | 200 | 37.8% (32.6%–43.6%) | 34.1% | 569 |
| fu_audio_st_lr | 1500 | 0.188 | same latency as 700 ms | 626 (587–659) | 200 | 41.3% (36.3%–46.5%) | 37.9% | 529 |
| fu_late_asrp_ft | 1500 | 0.344 | same latency as 700 ms | 586 (515–649) | 200 | 34.0% (28.0%–41.0%) | 30.3% | 619 |
| fu_late_audio_asr | 1500 | 0.307 | same latency as 700 ms | 673 (628–709) | 200 | 36.7% (32.5%–41.1%) | 32.9% | 583 |
| fu_late_audio_asrp | 1500 | 0.315 | same latency as 700 ms | 657 (620–689) | 200 | 34.8% (30.6%–38.9%) | 30.9% | 608 |
| fu_late_audio_asrp_ft | 1500 | 0.337 | same latency as 700 ms | 581 (516–641) | 200 | 34.1% (28.3%–40.7%) | 30.4% | 619 |
| fu_late_audio_asrp_st | 1500 | 0.320 | same latency as 700 ms | 657 (615–695) | 200 | 34.8% (30.5%–39.1%) | 31.1% | 608 |
| fu_late_audio_asrp_st_ft | 1500 | 0.341 | same latency as 700 ms | 594 (527–653) | 200 | 33.6% (27.9%–40.2%) | 29.9% | 627 |
| fu_late_audio_ft | 1500 | 0.331 | same latency as 700 ms | 567 (495–630) | 200 | 36.2% (29.3%–44.3%) | 32.7% | 590 |
| fu_late_audio_st | 1500 | 0.306 | same latency as 700 ms | 654 (612–689) | 200 | 38.8% (34.2%–44.1%) | 35.3% | 557 |
| fu_manual_text_lr | 1500 | 0.234 | same latency as 700 ms | 667 (612–712) | 200 | 29.4% (25.8%–32.7%) | 25.1% | 688 |
| fu_manual_text_lr-asrtest | 1500 | 0.225 | same latency as 700 ms | 723 (680–764) | 200 | 42.6% (37.1%–46.9%) | 39.3% | 516 |
| fu_manualw_text_lr | 1500 | 0.187 | same latency as 700 ms | 662 (605–719) | 200 | 31.8% (28.0%–34.8%) | 27.8% | 653 |
| fu_mfull_text_lr | 1500 | 0.234 | same latency as 700 ms | 667 (612–712) | 200 | 29.4% (25.8%–32.7%) | 25.1% | 688 |
| fu_mfull_text_lr-asrtest | 1500 | 0.225 | same latency as 700 ms | 723 (680–764) | 200 | 42.6% (37.1%–46.9%) | 39.3% | 516 |
| lgbm-ami_headset | 1500 | 0.200 | same latency as 700 ms | 631 (586–683) | 200 | 49.2% (46.0%–52.3%) | 46.5% | 454 |
| lgbm_text-ami_headset | 1500 | 0.236 | same latency as 700 ms | 672 (617–718) | 200 | 31.8% (28.2%–35.4%) | 27.5% | 652 |
| lr-ami_headset | 1500 | 0.183 | same latency as 700 ms | 665 (605–726) | 200 | 41.4% (36.0%–45.6%) | 38.2% | 528 |
| lr_text-ami_headset | 1500 | 0.235 | same latency as 700 ms | 655 (588–723) | 200 | 31.1% (26.9%–34.6%) | 26.8% | 663 |
| rf-ami_headset | 1500 | 0.242 | same latency as 700 ms | 638 (594–678) | 200 | 44.4% (39.8%–48.7%) | 41.3% | 497 |
| smartturn_ft_amionly_s0 | 1500 | 0.459 | same latency as 700 ms | 618 (539–688) | 200 | 31.6% (24.9%–39.6%) | 27.4% | 656 |
| smartturn_ft_amionly_s1 | 1500 | 0.625 | same latency as 700 ms | 595 (526–659) | 200 | 33.0% (26.3%–41.0%) | 29.1% | 635 |
| smartturn_ft_frozen_s0 | 1500 | 0.390 | same latency as 700 ms | 616 (553–670) | 200 | 34.8% (29.0%–41.2%) | 31.0% | 608 |
| smartturn_ft_main_s0 | 1500 | 0.353 | same latency as 700 ms | 566 (483–638) | 200 | 36.3% (29.1%–45.2%) | 32.9% | 588 |
| smartturn_ft_main_s1 | 1500 | 0.129 | same latency as 700 ms | 556 (469–637) | 200 | 38.7% (30.3%–48.2%) | 35.6% | 558 |
| smartturn_ft_n1000_s0 | 1500 | 0.492 | same latency as 700 ms | 598 (495–695) | 200 | 38.7% (30.4%–50.2%) | 35.2% | 557 |
| smartturn_ft_n1000_s1 | 1500 | 0.405 | same latency as 700 ms | 578 (480–663) | 200 | 41.8% (34.3%–51.8%) | 38.5% | 524 |
| smartturn_ft_n2000_s0 | 1500 | 0.243 | same latency as 700 ms | 598 (516–669) | 200 | 34.6% (27.4%–44.6%) | 31.0% | 612 |
| smartturn_ft_n2000_s1 | 1500 | 0.191 | same latency as 700 ms | 573 (493–638) | 200 | 35.6% (28.5%–44.5%) | 32.0% | 597 |
| smartturn_ft_n500_s0 | 1500 | 0.121 | same latency as 700 ms | 554 (477–634) | 200 | 42.0% (34.3%–51.7%) | 39.4% | 521 |
| smartturn_ft_n500_s1 | 1500 | 0.129 | same latency as 700 ms | 601 (538–653) | 200 | 38.8% (34.1%–45.1%) | 35.8% | 556 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 1500 | 0.380 | same latency as 700 ms | 586 (521–648) | 200 | 38.0% (31.7%–46.1%) | 34.4% | 566 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.388 | same latency as 700 ms | 604 (526–671) | 200 | 32.7% (25.6%–40.9%) | 28.6% | 639 |
| smartturn_ft_whisper_amionly_s1 | 1500 | 0.576 | same latency as 700 ms | 572 (481–651) | 200 | 34.8% (27.0%–45.0%) | 31.2% | 608 |
| smartturn_v3 | 1500 | 0.455 | same latency as 700 ms | 699 (640–756) | 200 | 51.8% (47.1%–57.0%) | 49.3% | 433 |

![latency vs interruptions](eval_ami_headset_bobsim.png)
