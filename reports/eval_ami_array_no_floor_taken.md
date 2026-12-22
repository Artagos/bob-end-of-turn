# Evaluation: `data/manifests/ami_array.parquet`, split `test`

8201 examples, 7.1% shifts. Holds with known pause_ms: 7617/7617 (0 excluded from interruption rates).

Dropped 1513 examples whose clip contains the next speaker (`--drop-leak`). Subset `reason != 'floor_taken'`: kept 15932/19887 examples (val and test). Brackets: 95% bootstrap interval, 1000 resamples of whole speakers; test has 16 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| fu_asrp_text_lr | 100.0% | 0.698 (0.673–0.731) | 0.635 | 0.201 | 0.082 | 0.210 | val |
| fu_asrp_text_meta_lr | 100.0% | 0.711 (0.679–0.746) | 0.648 | 0.216 | 0.080 | 0.209 | val |
| fu_asr_text_lr | 100.0% | 0.694 (0.658–0.731) | 0.645 | 0.214 | 0.078 | 0.196 | val |
| fu_audio_asr_lgbm | 100.0% | 0.725 (0.697–0.758) | 0.664 | 0.231 | 0.076 | 0.208 | val |
| fu_audio_asr_lr | 100.0% | 0.724 (0.689–0.758) | 0.667 | 0.217 | 0.078 | 0.188 | val |
| fu_audio_asrp_lgbm | 100.0% | 0.732 (0.706–0.764) | 0.668 | 0.211 | 0.079 | 0.179 | val |
| fu_audio_asrp_lr | 100.0% | 0.733 (0.709–0.764) | 0.677 | 0.222 | 0.082 | 0.201 | val |
| fu_audio_asrp_st_lgbm | 100.0% | 0.734 (0.707–0.767) | 0.661 | 0.231 | 0.080 | 0.216 | val |
| fu_audio_asrp_st_lr | 100.0% | 0.731 (0.706–0.761) | 0.658 | 0.230 | 0.081 | 0.228 | val |
| fu_audio_asrp_st_meta_lr | 100.0% | 0.735 (0.708–0.767) | 0.667 | 0.234 | 0.079 | 0.215 | val |
| fu_audio_asr_st_lr | 100.0% | 0.717 (0.683–0.748) | 0.653 | 0.219 | 0.078 | 0.204 | val |
| fu_audio_lgbm | 100.0% | 0.703 (0.675–0.732) | 0.649 | 0.219 | 0.078 | 0.217 | val |
| fu_audio_lr | 100.0% | 0.694 (0.657–0.726) | 0.637 | 0.205 | 0.079 | 0.205 | val |
| fu_audio_manual_lgbm | 100.0% | 0.757 (0.720–0.795) | 0.696 | 0.258 | 0.076 | 0.192 | val |
| fu_audio_manual_lgbm-asrtest | 100.0% | 0.703 (0.667–0.741) | 0.653 | 0.210 | 0.079 | 0.190 | val |
| fu_audio_manual_lr | 100.0% | 0.764 (0.730–0.800) | 0.691 | 0.246 | 0.079 | 0.213 | val |
| fu_audio_manual_lr-asrtest | 100.0% | 0.711 (0.677–0.746) | 0.644 | 0.223 | 0.084 | 0.249 | val |
| fu_audio_manualw_lr | 100.0% | 0.762 (0.724–0.799) | 0.705 | 0.242 | 0.079 | 0.158 | val |
| fu_audio_manualw_lr-asrtest | 100.0% | 0.762 (0.724–0.799) | 0.705 | 0.242 | 0.079 | 0.158 | val |
| fu_audio_mfull_lgbm | 100.0% | 0.757 (0.720–0.795) | 0.696 | 0.258 | 0.076 | 0.192 | val |
| fu_audio_mfull_lgbm-asrtest | 100.0% | 0.703 (0.667–0.741) | 0.653 | 0.210 | 0.079 | 0.190 | val |
| fu_audio_mfull_lr | 100.0% | 0.764 (0.730–0.800) | 0.691 | 0.246 | 0.079 | 0.213 | val |
| fu_audio_mfull_lr-asrtest | 100.0% | 0.711 (0.677–0.746) | 0.644 | 0.223 | 0.084 | 0.249 | val |
| fu_audio_st_lgbm | 100.0% | 0.702 (0.674–0.731) | 0.660 | 0.220 | 0.078 | 0.212 | val |
| fu_audio_st_lr | 100.0% | 0.686 (0.650–0.717) | 0.632 | 0.205 | 0.078 | 0.215 | val |
| fu_late_asrp_ft | 100.0% | 0.791 (0.763–0.825) | 0.728 | 0.260 | 0.121 | 0.353 | val |
| fu_late_audio_asr | 100.0% | 0.739 (0.709–0.772) | 0.676 | 0.229 | 0.117 | 0.328 | val |
| fu_late_audio_asrp | 100.0% | 0.742 (0.717–0.774) | 0.672 | 0.217 | 0.118 | 0.312 | val |
| fu_late_audio_asrp_ft | 100.0% | 0.789 (0.761–0.824) | 0.726 | 0.258 | 0.121 | 0.353 | val |
| fu_late_audio_asrp_st | 100.0% | 0.737 (0.715–0.766) | 0.668 | 0.231 | 0.118 | 0.347 | val |
| fu_late_audio_asrp_st_ft | 100.0% | 0.789 (0.761–0.824) | 0.726 | 0.258 | 0.121 | 0.352 | val |
| fu_late_audio_ft | 100.0% | 0.782 (0.750–0.818) | 0.713 | 0.235 | 0.123 | 0.323 | val |
| fu_late_audio_st | 100.0% | 0.696 (0.667–0.722) | 0.641 | 0.197 | 0.121 | 0.318 | val |
| fu_manual_text_lr | 100.0% | 0.747 (0.711–0.785) | 0.683 | 0.248 | 0.077 | 0.229 | val |
| fu_manual_text_lr-asrtest | 100.0% | 0.684 (0.647–0.722) | 0.634 | 0.205 | 0.083 | 0.226 | val |
| fu_manualw_text_lr | 100.0% | 0.749 (0.710–0.791) | 0.678 | 0.224 | 0.081 | 0.161 | val |
| fu_mfull_text_lr | 100.0% | 0.747 (0.711–0.785) | 0.683 | 0.248 | 0.077 | 0.229 | val |
| fu_mfull_text_lr-asrtest | 100.0% | 0.684 (0.647–0.722) | 0.634 | 0.205 | 0.083 | 0.226 | val |
| lgbm | 100.0% | 0.703 (0.675–0.732) | 0.649 | 0.219 | 0.078 | 0.217 | val |
| lgbm-ami_headset | 100.0% | 0.653 (0.630–0.680) | 0.602 | 0.170 | 0.089 | 0.222 | val |
| lgbm_text | 100.0% | 0.753 (0.721–0.789) | 0.692 | 0.260 | 0.081 | 0.232 | val |
| lgbm_text-ami_headset | 100.0% | 0.743 (0.713–0.776) | 0.685 | 0.236 | 0.087 | 0.229 | val |
| lr | 100.0% | 0.694 (0.657–0.726) | 0.637 | 0.205 | 0.079 | 0.205 | val |
| lr-ami_headset | 100.0% | 0.685 (0.654–0.715) | 0.641 | 0.205 | 0.099 | 0.267 | val |
| lr_text | 100.0% | 0.757 (0.724–0.791) | 0.692 | 0.272 | 0.081 | 0.296 | val |
| lr_text-ami_headset | 100.0% | 0.740 (0.708–0.771) | 0.675 | 0.245 | 0.093 | 0.300 | val |
| rf | 100.0% | 0.696 (0.668–0.725) | 0.647 | 0.207 | 0.083 | 0.224 | val |
| rf-ami_headset | 100.0% | 0.679 (0.654–0.705) | 0.625 | 0.185 | 0.126 | 0.319 | val |
| smartturn_ft_amionly_s0 | 100.0% | 0.768 (0.729–0.807) | 0.706 | 0.252 | 0.188 | 0.504 | val |
| smartturn_ft_amionly_s1 | 100.0% | 0.781 (0.745–0.816) | 0.715 | 0.264 | 0.263 | 0.653 | val |
| smartturn_ft_frozen_s0 | 100.0% | 0.745 (0.709–0.779) | 0.684 | 0.221 | 0.152 | 0.322 | val |
| smartturn_ft_main_s0 | 100.0% | 0.780 (0.749–0.817) | 0.710 | 0.233 | 0.132 | 0.285 | val |
| smartturn_ft_main_s1 | 100.0% | 0.746 (0.699–0.789) | 0.687 | 0.226 | 0.133 | 0.212 | val |
| smartturn_ft_n1000_s0 | 100.0% | 0.745 (0.697–0.792) | 0.690 | 0.224 | 0.198 | 0.403 | val |
| smartturn_ft_n1000_s1 | 100.0% | 0.724 (0.682–0.767) | 0.693 | 0.226 | 0.152 | 0.389 | val |
| smartturn_ft_n2000_s0 | 100.0% | 0.770 (0.732–0.808) | 0.694 | 0.245 | 0.117 | 0.296 | val |
| smartturn_ft_n2000_s1 | 100.0% | 0.751 (0.709–0.792) | 0.696 | 0.227 | 0.172 | 0.188 | val |
| smartturn_ft_n500_s0 | 100.0% | 0.726 (0.692–0.769) | 0.675 | 0.213 | 0.150 | 0.053 | val |
| smartturn_ft_n500_s1 | 100.0% | 0.743 (0.710–0.779) | 0.677 | 0.226 | 0.202 | 0.150 | val |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 100.0% | 0.746 (0.714–0.780) | 0.684 | 0.235 | 0.213 | 0.454 | val |
| smartturn_ft_whisper_amionly_s0 | 100.0% | 0.782 (0.742–0.820) | 0.719 | 0.252 | 0.202 | 0.383 | val |
| smartturn_ft_whisper_amionly_s1 | 100.0% | 0.755 (0.707–0.802) | 0.704 | 0.234 | 0.278 | 0.599 | val |
| smartturn_v3 | 100.0% | 0.601 (0.574–0.626) | 0.578 | 0.159 | 0.303 | 0.131 | val |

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
| fu_asr_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_asrp_text_lr | 700 | 0.891 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_asrp_text_meta_lr | 700 | 0.898 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asr_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asr_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asr_st_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asrp_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asrp_lr | 700 | 0.895 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asrp_st_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asrp_st_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asrp_st_meta_lr | 700 | 0.875 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_lgbm | 700 | 0.475 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.0%) | 0.0% | 700 |
| fu_audio_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_manual_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_manual_lgbm-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_manual_lr | 700 | 0.676 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_manual_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_manualw_lr | 700 | 0.871 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_manualw_lr-asrtest | 700 | 0.871 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_mfull_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_mfull_lgbm-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_mfull_lr | 700 | 0.676 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_mfull_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_st_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_st_lr | 700 | 0.728 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_asrp_ft | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_audio_asr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_audio_asrp | 700 | 0.956 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_audio_asrp_ft | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_audio_asrp_st | 700 | 0.945 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_audio_asrp_st_ft | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_audio_ft | 700 | 0.829 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.0%) | 0.0% | 700 |
| fu_late_audio_st | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_manual_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_manual_text_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_manualw_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_mfull_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_mfull_text_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lgbm | 700 | 0.475 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.0%) | 0.0% | 700 |
| lgbm-ami_headset | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lgbm_text | 700 | 0.660 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lgbm_text-ami_headset | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lr-ami_headset | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lr_text | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lr_text-ami_headset | 700 | 0.801 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| rf | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| rf-ami_headset | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_amionly_s0 | 700 | 0.929 | same interruptions as 700 ms | 695 (691–698) | 700 | 28.8% (25.8%–32.1%) | 0.2% | 698 |
| smartturn_ft_amionly_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_frozen_s0 | 700 | 0.973 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.0%) | 0.0% | 700 |
| smartturn_ft_main_s0 | 700 | 0.950 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_main_s1 | 700 | 0.983 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_n1000_s0 | 700 | 0.985 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_n1000_s1 | 700 | 0.955 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.0%) | 0.0% | 700 |
| smartturn_ft_n2000_s0 | 700 | 0.960 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.8%–32.1%) | 0.0% | 700 |
| smartturn_ft_n2000_s1 | 700 | 0.988 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_n500_s0 | 700 | 0.987 | same interruptions as 700 ms | 698 (696–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_n500_s1 | 700 | 0.992 | same interruptions as 700 ms | 698 (696–700) | 700 | 28.7% (25.8%–32.1%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 700 | 0.903 | same interruptions as 700 ms | 697 (693–699) | 700 | 28.7% (25.8%–32.0%) | 0.1% | 700 |
| smartturn_ft_whisper_amionly_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_s1 | 700 | 0.877 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.8% (25.8%–32.1%) | 0.1% | 699 |
| smartturn_v3 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_asr_text_lr | 1500 | 0.203 | same interruptions as 700 ms | 779 (702–868) | 200 | 31.2% (26.0%–35.9%) | 27.0% | 662 |
| fu_asrp_text_lr | 1500 | 0.227 | same interruptions as 700 ms | 801 (731–869) | 200 | 30.9% (25.9%–35.1%) | 26.9% | 666 |
| fu_asrp_text_meta_lr | 1500 | 0.224 | same interruptions as 700 ms | 803 (717–902) | 200 | 29.5% (23.4%–35.0%) | 25.5% | 688 |
| fu_audio_asr_lgbm | 1500 | 0.209 | same interruptions as 700 ms | 714 (639–804) | 200 | 31.7% (26.6%–36.0%) | 27.5% | 655 |
| fu_audio_asr_lr | 1500 | 0.206 | same interruptions as 700 ms | 690 (592–804) | 200 | 32.0% (26.5%–36.8%) | 28.4% | 649 |
| fu_audio_asr_st_lr | 1500 | 0.211 | same interruptions as 700 ms | 750 (656–860) | 200 | 31.5% (26.9%–35.0%) | 27.7% | 657 |
| fu_audio_asrp_lgbm | 1500 | 0.214 | same interruptions as 700 ms | 705 (649–773) | 200 | 31.5% (27.0%–35.4%) | 27.7% | 657 |
| fu_audio_asrp_lr | 1500 | 0.225 | same interruptions as 700 ms | 712 (631–803) | 200 | 31.1% (26.1%–35.5%) | 27.4% | 663 |
| fu_audio_asrp_st_lgbm | 1500 | 0.217 | same interruptions as 700 ms | 734 (666–807) | 200 | 30.8% (25.8%–34.8%) | 26.8% | 668 |
| fu_audio_asrp_st_lr | 1500 | 0.227 | same interruptions as 700 ms | 736 (662–830) | 200 | 30.7% (25.6%–34.7%) | 26.9% | 670 |
| fu_audio_asrp_st_meta_lr | 1500 | 0.222 | same interruptions as 700 ms | 730 (623–851) | 200 | 29.8% (24.1%–34.4%) | 25.8% | 682 |
| fu_audio_lgbm | 1500 | 0.220 | same interruptions as 700 ms | 754 (689–827) | 200 | 31.8% (27.0%–36.1%) | 27.5% | 653 |
| fu_audio_lr | 1500 | 0.212 | same interruptions as 700 ms | 763 (652–893) | 200 | 32.9% (26.5%–38.8%) | 29.0% | 636 |
| fu_audio_manual_lgbm | 1500 | 0.190 | same interruptions as 700 ms | 630 (567–702) | 200 | 31.3% (27.0%–34.8%) | 27.2% | 661 |
| fu_audio_manual_lgbm-asrtest | 1500 | 0.195 | same interruptions as 700 ms | 752 (656–872) | 200 | 32.2% (26.1%–38.0%) | 28.2% | 647 |
| fu_audio_manual_lr | 1500 | 0.222 | same interruptions as 700 ms | 641 (574–713) | 200 | 31.7% (27.8%–35.1%) | 27.7% | 655 |
| fu_audio_manual_lr-asrtest | 1500 | 0.242 | same interruptions as 700 ms | 763 (662–875) | 200 | 31.7% (24.9%–38.1%) | 27.6% | 655 |
| fu_audio_manualw_lr | 1500 | 0.184 | same interruptions as 700 ms | 630 (557–722) | 200 | 31.4% (27.2%–34.6%) | 27.5% | 659 |
| fu_audio_manualw_lr-asrtest | 1500 | 0.184 | same interruptions as 700 ms | 630 (557–722) | 200 | 31.4% (27.2%–34.6%) | 27.5% | 659 |
| fu_audio_mfull_lgbm | 1500 | 0.190 | same interruptions as 700 ms | 630 (567–702) | 200 | 31.3% (27.0%–34.8%) | 27.2% | 661 |
| fu_audio_mfull_lgbm-asrtest | 1500 | 0.195 | same interruptions as 700 ms | 752 (656–872) | 200 | 32.2% (26.1%–38.0%) | 28.2% | 647 |
| fu_audio_mfull_lr | 1500 | 0.222 | same interruptions as 700 ms | 641 (574–713) | 200 | 31.7% (27.8%–35.1%) | 27.7% | 655 |
| fu_audio_mfull_lr-asrtest | 1500 | 0.242 | same interruptions as 700 ms | 763 (662–875) | 200 | 31.7% (24.9%–38.1%) | 27.6% | 655 |
| fu_audio_st_lgbm | 1500 | 0.225 | same interruptions as 700 ms | 743 (675–826) | 200 | 31.2% (26.0%–35.9%) | 27.1% | 661 |
| fu_audio_st_lr | 1500 | 0.221 | same interruptions as 700 ms | 805 (686–938) | 200 | 31.9% (26.3%–36.7%) | 28.1% | 651 |
| fu_late_asrp_ft | 1500 | 0.367 | same interruptions as 700 ms | 505 (425–586) | 200 | 33.7% (26.2%–40.2%) | 30.3% | 624 |
| fu_late_audio_asr | 1500 | 0.346 | same interruptions as 700 ms | 694 (606–791) | 200 | 30.9% (25.9%–35.5%) | 26.8% | 666 |
| fu_late_audio_asrp | 1500 | 0.351 | same interruptions as 700 ms | 688 (602–786) | 200 | 31.1% (26.1%–35.5%) | 27.2% | 663 |
| fu_late_audio_asrp_ft | 1500 | 0.366 | same interruptions as 700 ms | 505 (427–585) | 200 | 34.1% (26.5%–40.7%) | 30.6% | 619 |
| fu_late_audio_asrp_st | 1500 | 0.360 | same interruptions as 700 ms | 725 (659–803) | 200 | 30.3% (25.5%–34.3%) | 26.2% | 675 |
| fu_late_audio_asrp_st_ft | 1500 | 0.366 | same interruptions as 700 ms | 507 (428–587) | 200 | 34.0% (26.5%–40.6%) | 30.6% | 620 |
| fu_late_audio_ft | 1500 | 0.386 | same interruptions as 700 ms | 545 (452–637) | 200 | 33.3% (25.7%–41.5%) | 29.9% | 630 |
| fu_late_audio_st | 1500 | 0.366 | same interruptions as 700 ms | 834 (786–895) | 200 | 29.7% (25.2%–33.7%) | 25.4% | 684 |
| fu_manual_text_lr | 1500 | 0.230 | same interruptions as 700 ms | 683 (611–750) | 200 | 30.5% (27.1%–33.8%) | 26.3% | 673 |
| fu_manual_text_lr-asrtest | 1500 | 0.235 | same interruptions as 700 ms | 803 (722–901) | 200 | 30.7% (24.5%–36.5%) | 26.3% | 670 |
| fu_manualw_text_lr | 1500 | 0.192 | same interruptions as 700 ms | 670 (590–759) | 200 | 30.8% (27.3%–33.7%) | 26.7% | 667 |
| fu_mfull_text_lr | 1500 | 0.230 | same interruptions as 700 ms | 683 (611–750) | 200 | 30.5% (27.1%–33.8%) | 26.3% | 673 |
| fu_mfull_text_lr-asrtest | 1500 | 0.235 | same interruptions as 700 ms | 803 (722–901) | 200 | 30.7% (24.5%–36.5%) | 26.3% | 670 |
| lgbm | 1500 | 0.220 | same interruptions as 700 ms | 754 (689–827) | 200 | 31.8% (27.0%–36.1%) | 27.5% | 653 |
| lgbm-ami_headset | 1500 | 0.256 | same interruptions as 700 ms | 837 (762–917) | 200 | 35.6% (29.5%–40.8%) | 31.5% | 597 |
| lgbm_text | 1500 | 0.214 | same interruptions as 700 ms | 636 (577–698) | 200 | 31.0% (27.0%–34.2%) | 27.1% | 665 |
| lgbm_text-ami_headset | 1500 | 0.245 | same interruptions as 700 ms | 661 (587–725) | 200 | 32.4% (28.6%–36.2%) | 28.4% | 644 |
| lr | 1500 | 0.212 | same interruptions as 700 ms | 761 (650–890) | 200 | 33.0% (26.5%–38.9%) | 29.1% | 635 |
| lr-ami_headset | 1500 | 0.292 | same interruptions as 700 ms | 788 (719–871) | 200 | 31.4% (26.4%–35.6%) | 27.3% | 659 |
| lr_text | 1500 | 0.259 | same interruptions as 700 ms | 652 (589–724) | 200 | 30.5% (27.0%–33.7%) | 26.3% | 672 |
| lr_text-ami_headset | 1500 | 0.283 | same interruptions as 700 ms | 679 (611–752) | 200 | 31.9% (27.6%–36.3%) | 28.1% | 651 |
| rf | 1500 | 0.242 | same interruptions as 700 ms | 757 (674–843) | 200 | 32.6% (27.2%–37.3%) | 28.5% | 640 |
| rf-ami_headset | 1500 | 0.376 | same interruptions as 700 ms | 777 (712–847) | 200 | 34.4% (29.4%–38.7%) | 30.6% | 613 |
| smartturn_ft_amionly_s0 | 1500 | 0.502 | same interruptions as 700 ms | 565 (483–663) | 200 | 34.2% (25.7%–41.6%) | 30.7% | 617 |
| smartturn_ft_amionly_s1 | 1500 | 0.647 | same interruptions as 700 ms | 567 (480–666) | 200 | 32.4% (25.1%–39.6%) | 28.7% | 643 |
| smartturn_ft_frozen_s0 | 1500 | 0.435 | same interruptions as 700 ms | 630 (551–714) | 200 | 32.6% (26.3%–38.3%) | 28.9% | 640 |
| smartturn_ft_main_s0 | 1500 | 0.378 | same interruptions as 700 ms | 529 (439–624) | 200 | 34.4% (26.6%–42.8%) | 31.0% | 614 |
| smartturn_ft_main_s1 | 1500 | 0.276 | same interruptions as 700 ms | 590 (489–720) | 200 | 35.9% (26.6%–44.8%) | 32.5% | 592 |
| smartturn_ft_n1000_s0 | 1500 | 0.490 | same interruptions as 700 ms | 587 (505–680) | 200 | 35.4% (27.0%–44.4%) | 32.2% | 599 |
| smartturn_ft_n1000_s1 | 1500 | 0.448 | same interruptions as 700 ms | 598 (509–683) | 200 | 35.1% (27.8%–42.7%) | 31.7% | 604 |
| smartturn_ft_n2000_s0 | 1500 | 0.289 | same interruptions as 700 ms | 585 (511–660) | 200 | 33.9% (25.7%–43.1%) | 30.6% | 621 |
| smartturn_ft_n2000_s1 | 1500 | 0.307 | same interruptions as 700 ms | 578 (496–659) | 200 | 35.1% (27.2%–43.4%) | 32.0% | 604 |
| smartturn_ft_n500_s0 | 1500 | 0.137 | same interruptions as 700 ms | 667 (559–757) | 200 | 33.5% (26.6%–42.2%) | 29.7% | 627 |
| smartturn_ft_n500_s1 | 1500 | 0.288 | same interruptions as 700 ms | 710 (646–767) | 200 | 31.7% (26.5%–37.1%) | 28.0% | 655 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 1500 | 0.498 | same interruptions as 700 ms | 690 (602–786) | 200 | 30.3% (24.2%–36.1%) | 26.1% | 676 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.421 | same interruptions as 700 ms | 536 (448–635) | 200 | 34.0% (25.3%–42.6%) | 30.5% | 619 |
| smartturn_ft_whisper_amionly_s1 | 1500 | 0.684 | same interruptions as 700 ms | 572 (484–641) | 200 | 35.4% (26.4%–47.1%) | 31.9% | 599 |
| smartturn_v3 | 1500 | 0.772 | same interruptions as 700 ms | 1024 (960–1088) | 1500 | 32.2% (28.5%–36.3%) | 27.8% | 647 |
| fu_asr_text_lr | 1500 | 0.205 | same latency as 700 ms | 785 (706–878) | 200 | 30.7% (25.7%–35.4%) | 26.5% | 669 |
| fu_asrp_text_lr | 1500 | 0.227 | same latency as 700 ms | 801 (731–869) | 200 | 30.9% (25.9%–35.1%) | 26.9% | 666 |
| fu_asrp_text_meta_lr | 1500 | 0.227 | same latency as 700 ms | 814 (733–907) | 200 | 28.8% (22.9%–34.2%) | 24.6% | 698 |
| fu_audio_asr_lgbm | 1500 | 0.218 | same latency as 700 ms | 763 (684–855) | 200 | 29.0% (24.3%–33.2%) | 24.6% | 694 |
| fu_audio_asr_lr | 1500 | 0.215 | same latency as 700 ms | 748 (657–853) | 200 | 29.3% (24.1%–33.9%) | 25.2% | 691 |
| fu_audio_asr_st_lr | 1500 | 0.230 | same latency as 700 ms | 826 (746–921) | 200 | 26.6% (22.8%–29.7%) | 22.3% | 737 |
| fu_audio_asrp_lgbm | 1500 | 0.228 | same latency as 700 ms | 777 (724–839) | 200 | 28.2% (24.1%–31.6%) | 24.0% | 709 |
| fu_audio_asrp_lr | 1500 | 0.239 | same latency as 700 ms | 801 (697–917) | 200 | 27.6% (23.1%–31.6%) | 23.4% | 719 |
| fu_audio_asrp_st_lgbm | 1500 | 0.239 | same latency as 700 ms | 803 (746–866) | 200 | 26.5% (22.1%–30.1%) | 22.0% | 739 |
| fu_audio_asrp_st_lr | 1500 | 0.249 | same latency as 700 ms | 830 (753–924) | 200 | 25.7% (21.2%–29.2%) | 21.2% | 756 |
| fu_audio_asrp_st_meta_lr | 1500 | 0.253 | same latency as 700 ms | 830 (736–937) | 200 | 23.8% (19.2%–27.5%) | 18.9% | 798 |
| fu_audio_lgbm | 1500 | 0.215 | same latency as 700 ms | 712 (645–789) | 200 | 33.9% (28.9%–38.4%) | 29.9% | 622 |
| fu_audio_lr | 1500 | 0.217 | same latency as 700 ms | 781 (665–914) | 200 | 31.2% (24.9%–36.9%) | 27.2% | 662 |
| fu_audio_manual_lgbm | 1500 | 0.204 | same latency as 700 ms | 748 (669–820) | 200 | 23.8% (20.9%–26.4%) | 19.0% | 797 |
| fu_audio_manual_lgbm-asrtest | 1500 | 0.194 | same latency as 700 ms | 732 (640–849) | 200 | 33.6% (27.2%–39.7%) | 29.9% | 625 |
| fu_audio_manual_lr | 1500 | 0.287 | same latency as 700 ms | 761 (679–845) | 200 | 22.7% (20.1%–25.0%) | 17.7% | 822 |
| fu_audio_manual_lr-asrtest | 1500 | 0.256 | same latency as 700 ms | 819 (720–932) | 200 | 28.1% (22.1%–33.4%) | 23.6% | 711 |
| fu_audio_manualw_lr | 1500 | 0.221 | same latency as 700 ms | 739 (655–822) | 200 | 25.3% (22.0%–28.1%) | 20.6% | 763 |
| fu_audio_manualw_lr-asrtest | 1500 | 0.221 | same latency as 700 ms | 739 (655–822) | 200 | 25.3% (22.0%–28.1%) | 20.6% | 763 |
| fu_audio_mfull_lgbm | 1500 | 0.204 | same latency as 700 ms | 748 (669–820) | 200 | 23.8% (20.9%–26.4%) | 19.0% | 797 |
| fu_audio_mfull_lgbm-asrtest | 1500 | 0.194 | same latency as 700 ms | 732 (640–849) | 200 | 33.6% (27.2%–39.7%) | 29.9% | 625 |
| fu_audio_mfull_lr | 1500 | 0.287 | same latency as 700 ms | 761 (679–845) | 200 | 22.7% (20.1%–25.0%) | 17.7% | 822 |
| fu_audio_mfull_lr-asrtest | 1500 | 0.256 | same latency as 700 ms | 819 (720–932) | 200 | 28.1% (22.1%–33.4%) | 23.6% | 711 |
| fu_audio_st_lgbm | 1500 | 0.225 | same latency as 700 ms | 743 (675–826) | 200 | 31.2% (26.0%–35.9%) | 27.1% | 661 |
| fu_audio_st_lr | 1500 | 0.225 | same latency as 700 ms | 819 (703–948) | 200 | 30.8% (25.3%–35.2%) | 26.8% | 668 |
| fu_late_asrp_ft | 1500 | 0.445 | same latency as 700 ms | 708 (613–794) | 200 | 23.9% (19.2%–28.6%) | 19.4% | 794 |
| fu_late_audio_asr | 1500 | 0.356 | same latency as 700 ms | 730 (635–828) | 200 | 28.1% (23.6%–32.3%) | 23.7% | 709 |
| fu_late_audio_asrp | 1500 | 0.362 | same latency as 700 ms | 723 (637–818) | 200 | 28.6% (23.7%–32.9%) | 24.3% | 701 |
| fu_late_audio_asrp_ft | 1500 | 0.442 | same latency as 700 ms | 701 (599–792) | 200 | 24.3% (19.4%–29.3%) | 19.9% | 786 |
| fu_late_audio_asrp_st | 1500 | 0.376 | same latency as 700 ms | 781 (716–863) | 200 | 27.1% (22.9%–30.6%) | 22.7% | 728 |
| fu_late_audio_asrp_st_ft | 1500 | 0.438 | same latency as 700 ms | 701 (599–792) | 200 | 24.8% (19.7%–29.8%) | 20.4% | 775 |
| fu_late_audio_ft | 1500 | 0.444 | same latency as 700 ms | 719 (601–815) | 200 | 26.1% (20.3%–33.0%) | 21.8% | 746 |
| fu_late_audio_st | 1500 | 0.352 | same latency as 700 ms | 768 (714–838) | 200 | 33.6% (28.8%–37.9%) | 29.7% | 626 |
| fu_manual_text_lr | 1500 | 0.248 | same latency as 700 ms | 759 (674–826) | 200 | 25.2% (22.5%–27.9%) | 20.3% | 766 |
| fu_manual_text_lr-asrtest | 1500 | 0.232 | same latency as 700 ms | 781 (695–878) | 200 | 32.1% (25.7%–38.1%) | 27.9% | 648 |
| fu_manualw_text_lr | 1500 | 0.226 | same latency as 700 ms | 759 (679–845) | 200 | 25.2% (22.3%–27.7%) | 20.3% | 765 |
| fu_mfull_text_lr | 1500 | 0.248 | same latency as 700 ms | 759 (674–826) | 200 | 25.2% (22.5%–27.9%) | 20.3% | 766 |
| fu_mfull_text_lr-asrtest | 1500 | 0.232 | same latency as 700 ms | 781 (695–878) | 200 | 32.1% (25.7%–38.1%) | 27.9% | 648 |
| lgbm | 1500 | 0.215 | same latency as 700 ms | 712 (645–789) | 200 | 33.9% (28.9%–38.4%) | 29.9% | 622 |
| lgbm-ami_headset | 1500 | 0.244 | same latency as 700 ms | 692 (624–768) | 200 | 44.2% (38.0%–49.4%) | 41.0% | 498 |
| lgbm_text | 1500 | 0.264 | same latency as 700 ms | 757 (672–843) | 200 | 25.0% (22.1%–27.4%) | 20.2% | 769 |
| lgbm_text-ami_headset | 1500 | 0.281 | same latency as 700 ms | 768 (683–838) | 200 | 26.8% (23.7%–30.2%) | 22.1% | 734 |
| lr | 1500 | 0.215 | same latency as 700 ms | 779 (663–912) | 200 | 31.6% (25.3%–37.4%) | 27.7% | 656 |
| lr-ami_headset | 1500 | 0.294 | same latency as 700 ms | 803 (733–893) | 200 | 30.9% (25.9%–35.0%) | 26.7% | 667 |
| lr_text | 1500 | 0.323 | same latency as 700 ms | 785 (700–862) | 200 | 22.6% (20.0%–24.8%) | 17.6% | 824 |
| lr_text-ami_headset | 1500 | 0.346 | same latency as 700 ms | 799 (716–873) | 200 | 24.6% (21.2%–27.6%) | 19.9% | 780 |
| rf | 1500 | 0.242 | same latency as 700 ms | 757 (674–843) | 200 | 32.6% (27.2%–37.3%) | 28.5% | 640 |
| rf-ami_headset | 1500 | 0.356 | same latency as 700 ms | 721 (657–791) | 200 | 38.9% (33.3%–43.4%) | 35.4% | 556 |
| smartturn_ft_amionly_s0 | 1500 | 0.639 | same latency as 700 ms | 745 (644–861) | 200 | 24.1% (18.0%–30.2%) | 19.2% | 790 |
| smartturn_ft_amionly_s1 | 1500 | 0.789 | same latency as 700 ms | 754 (673–832) | 200 | 23.8% (18.7%–29.3%) | 19.0% | 796 |
| smartturn_ft_frozen_s0 | 1500 | 0.502 | same latency as 700 ms | 728 (648–812) | 200 | 27.6% (22.5%–32.5%) | 23.4% | 718 |
| smartturn_ft_main_s0 | 1500 | 0.476 | same latency as 700 ms | 701 (589–799) | 200 | 27.0% (21.0%–34.3%) | 22.7% | 730 |
| smartturn_ft_main_s1 | 1500 | 0.399 | same latency as 700 ms | 708 (605–832) | 200 | 28.9% (21.5%–36.5%) | 24.8% | 696 |
| smartturn_ft_n1000_s0 | 1500 | 0.577 | same latency as 700 ms | 712 (625–790) | 200 | 28.9% (22.3%–37.0%) | 24.7% | 697 |
| smartturn_ft_n1000_s1 | 1500 | 0.479 | same latency as 700 ms | 685 (593–766) | 200 | 30.9% (24.6%–38.3%) | 26.9% | 666 |
| smartturn_ft_n2000_s0 | 1500 | 0.424 | same latency as 700 ms | 752 (665–845) | 200 | 25.4% (19.1%–32.5%) | 21.0% | 762 |
| smartturn_ft_n2000_s1 | 1500 | 0.472 | same latency as 700 ms | 699 (594–787) | 200 | 29.0% (22.1%–36.9%) | 24.9% | 696 |
| smartturn_ft_n500_s0 | 1500 | 0.127 | same latency as 700 ms | 647 (546–730) | 200 | 34.3% (27.2%–43.2%) | 30.6% | 616 |
| smartturn_ft_n500_s1 | 1500 | 0.365 | same latency as 700 ms | 752 (680–815) | 200 | 30.1% (25.2%–35.4%) | 26.0% | 678 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 1500 | 0.536 | same latency as 700 ms | 736 (646–828) | 200 | 26.9% (21.5%–32.0%) | 22.3% | 733 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.648 | same latency as 700 ms | 734 (624–844) | 200 | 23.6% (17.5%–29.8%) | 18.8% | 801 |
| smartturn_ft_whisper_amionly_s1 | 1500 | 0.761 | same latency as 700 ms | 721 (610–816) | 200 | 29.4% (21.4%–40.1%) | 25.2% | 689 |
| smartturn_v3 | 1500 | 0.432 | same latency as 700 ms | 768 (700–837) | 200 | 44.9% (40.1%–49.7%) | 42.1% | 492 |

![latency vs interruptions](eval_ami_array_no_floor_taken.png)
