# Evaluation: `data/manifests/ami_headset_bobsim.parquet`, split `test`

8201 examples, 7.1% shifts. Holds with known pause_ms: 7617/7617 (0 excluded from interruption rates).

Dropped 1513 examples whose clip contains the next speaker (`--drop-leak`). Subset `reason != 'floor_taken'`: kept 15932/19887 examples (val and test). Brackets: 95% bootstrap interval, 1000 resamples of whole speakers; test has 16 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| fu_asrp_text_lr | 100.0% | 0.696 (0.656–0.741) | 0.640 | 0.227 | 0.078 | 0.220 | val |
| fu_asrp_text_meta_lr | 100.0% | 0.700 (0.661–0.743) | 0.647 | 0.206 | 0.077 | 0.188 | val |
| fu_asr_text_lr | 100.0% | 0.678 (0.639–0.723) | 0.631 | 0.219 | 0.082 | 0.232 | val |
| fu_audio_asr_lgbm | 100.0% | 0.718 (0.678–0.757) | 0.664 | 0.226 | 0.080 | 0.202 | val |
| fu_audio_asr_lr | 100.0% | 0.708 (0.665–0.749) | 0.659 | 0.211 | 0.078 | 0.188 | val |
| fu_audio_asrp_lgbm | 100.0% | 0.732 (0.695–0.766) | 0.667 | 0.229 | 0.079 | 0.206 | val |
| fu_audio_asrp_lr | 100.0% | 0.723 (0.681–0.763) | 0.661 | 0.217 | 0.077 | 0.192 | val |
| fu_audio_asrp_st_lgbm | 100.0% | 0.736 (0.700–0.770) | 0.675 | 0.242 | 0.081 | 0.220 | val |
| fu_audio_asrp_st_lr | 100.0% | 0.726 (0.688–0.766) | 0.655 | 0.235 | 0.077 | 0.220 | val |
| fu_audio_asrp_st_meta_lr | 100.0% | 0.727 (0.688–0.767) | 0.661 | 0.232 | 0.077 | 0.210 | val |
| fu_audio_asr_st_lr | 100.0% | 0.712 (0.676–0.751) | 0.658 | 0.215 | 0.082 | 0.194 | val |
| fu_audio_lgbm | 100.0% | 0.707 (0.667–0.746) | 0.657 | 0.210 | 0.080 | 0.182 | val |
| fu_audio_lr | 100.0% | 0.687 (0.645–0.729) | 0.634 | 0.201 | 0.079 | 0.195 | val |
| fu_audio_manual_lgbm | 100.0% | 0.764 (0.729–0.800) | 0.701 | 0.236 | 0.080 | 0.166 | val |
| fu_audio_manual_lgbm-asrtest | 100.0% | 0.692 (0.658–0.732) | 0.637 | 0.211 | 0.087 | 0.235 | val |
| fu_audio_manual_lr | 100.0% | 0.748 (0.713–0.788) | 0.682 | 0.236 | 0.081 | 0.192 | val |
| fu_audio_manual_lr-asrtest | 100.0% | 0.689 (0.650–0.731) | 0.643 | 0.213 | 0.090 | 0.244 | val |
| fu_audio_manualw_lr | 100.0% | 0.747 (0.707–0.790) | 0.681 | 0.217 | 0.079 | 0.138 | val |
| fu_audio_manualw_lr-asrtest | 100.0% | 0.747 (0.707–0.790) | 0.681 | 0.217 | 0.079 | 0.138 | val |
| fu_audio_mfull_lgbm | 100.0% | 0.764 (0.729–0.800) | 0.701 | 0.236 | 0.080 | 0.166 | val |
| fu_audio_mfull_lgbm-asrtest | 100.0% | 0.692 (0.658–0.732) | 0.637 | 0.211 | 0.087 | 0.235 | val |
| fu_audio_mfull_lr | 100.0% | 0.748 (0.713–0.788) | 0.682 | 0.236 | 0.081 | 0.192 | val |
| fu_audio_mfull_lr-asrtest | 100.0% | 0.689 (0.650–0.731) | 0.643 | 0.213 | 0.090 | 0.244 | val |
| fu_audio_st_lgbm | 100.0% | 0.715 (0.684–0.750) | 0.669 | 0.235 | 0.082 | 0.218 | val |
| fu_audio_st_lr | 100.0% | 0.697 (0.660–0.736) | 0.650 | 0.211 | 0.081 | 0.199 | val |
| fu_late_asrp_ft | 100.0% | 0.774 (0.741–0.808) | 0.708 | 0.247 | 0.117 | 0.325 | val |
| fu_late_audio_asr | 100.0% | 0.721 (0.681–0.762) | 0.662 | 0.223 | 0.116 | 0.315 | val |
| fu_late_audio_asrp | 100.0% | 0.733 (0.693–0.770) | 0.673 | 0.223 | 0.115 | 0.298 | val |
| fu_late_audio_asrp_ft | 100.0% | 0.775 (0.741–0.810) | 0.698 | 0.222 | 0.116 | 0.259 | val |
| fu_late_audio_asrp_st | 100.0% | 0.734 (0.698–0.770) | 0.674 | 0.225 | 0.115 | 0.306 | val |
| fu_late_audio_asrp_st_ft | 100.0% | 0.774 (0.740–0.809) | 0.694 | 0.219 | 0.116 | 0.255 | val |
| fu_late_audio_ft | 100.0% | 0.767 (0.734–0.803) | 0.693 | 0.259 | 0.116 | 0.378 | val |
| fu_late_audio_st | 100.0% | 0.708 (0.675–0.745) | 0.653 | 0.204 | 0.116 | 0.286 | val |
| fu_manual_text_lr | 100.0% | 0.747 (0.711–0.785) | 0.683 | 0.248 | 0.077 | 0.229 | val |
| fu_manual_text_lr-asrtest | 100.0% | 0.672 (0.633–0.716) | 0.637 | 0.202 | 0.086 | 0.233 | val |
| fu_manualw_text_lr | 100.0% | 0.749 (0.710–0.791) | 0.678 | 0.224 | 0.081 | 0.161 | val |
| fu_mfull_text_lr | 100.0% | 0.747 (0.711–0.785) | 0.683 | 0.248 | 0.077 | 0.229 | val |
| fu_mfull_text_lr-asrtest | 100.0% | 0.672 (0.633–0.716) | 0.637 | 0.202 | 0.086 | 0.233 | val |
| lgbm-ami_headset | 100.0% | 0.656 (0.621–0.689) | 0.611 | 0.175 | 0.083 | 0.195 | val |
| lgbm_text-ami_headset | 100.0% | 0.734 (0.699–0.769) | 0.662 | 0.208 | 0.083 | 0.190 | val |
| lr-ami_headset | 100.0% | 0.681 (0.639–0.723) | 0.633 | 0.196 | 0.082 | 0.184 | val |
| lr_text-ami_headset | 100.0% | 0.737 (0.697–0.778) | 0.678 | 0.239 | 0.080 | 0.224 | val |
| rf-ami_headset | 100.0% | 0.683 (0.644–0.719) | 0.630 | 0.195 | 0.094 | 0.254 | val |
| smartturn_ft_amionly_s0 | 100.0% | 0.769 (0.733–0.806) | 0.701 | 0.251 | 0.164 | 0.431 | val |
| smartturn_ft_amionly_s1 | 100.0% | 0.767 (0.737–0.801) | 0.706 | 0.247 | 0.262 | 0.573 | val |
| smartturn_ft_frozen_s0 | 100.0% | 0.746 (0.712–0.779) | 0.675 | 0.215 | 0.144 | 0.305 | val |
| smartturn_ft_main_s0 | 100.0% | 0.764 (0.732–0.800) | 0.696 | 0.225 | 0.137 | 0.272 | val |
| smartturn_ft_main_s1 | 100.0% | 0.754 (0.722–0.792) | 0.688 | 0.224 | 0.104 | 0.110 | val |
| smartturn_ft_n1000_s0 | 100.0% | 0.727 (0.694–0.765) | 0.659 | 0.226 | 0.219 | 0.572 | val |
| smartturn_ft_n1000_s1 | 100.0% | 0.702 (0.668–0.742) | 0.638 | 0.186 | 0.153 | 0.280 | val |
| smartturn_ft_n2000_s0 | 100.0% | 0.760 (0.724–0.797) | 0.701 | 0.242 | 0.113 | 0.221 | val |
| smartturn_ft_n2000_s1 | 100.0% | 0.750 (0.713–0.787) | 0.694 | 0.234 | 0.140 | 0.155 | val |
| smartturn_ft_n500_s0 | 100.0% | 0.712 (0.685–0.747) | 0.659 | 0.199 | 0.184 | 0.063 | val |
| smartturn_ft_n500_s1 | 100.0% | 0.727 (0.694–0.762) | 0.669 | 0.207 | 0.195 | 0.064 | val |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 100.0% | 0.741 (0.714–0.776) | 0.674 | 0.241 | 0.193 | 0.439 | val |
| smartturn_ft_whisper_amionly_s0 | 100.0% | 0.762 (0.732–0.797) | 0.705 | 0.245 | 0.184 | 0.346 | val |
| smartturn_ft_whisper_amionly_s1 | 100.0% | 0.753 (0.724–0.791) | 0.687 | 0.227 | 0.242 | 0.485 | val |
| smartturn_v3 | 100.0% | 0.585 (0.549–0.619) | 0.561 | 0.152 | 0.364 | 0.347 | val |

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
| fu_asrp_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_asrp_text_meta_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asr_lgbm | 700 | 0.704 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asr_lr | 700 | 0.656 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asr_st_lr | 700 | 0.822 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asrp_lgbm | 700 | 0.659 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asrp_lr | 700 | 0.552 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asrp_st_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asrp_st_lr | 700 | 0.769 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asrp_st_meta_lr | 700 | 0.717 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_lr | 700 | 0.838 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_manual_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_manual_lgbm-asrtest | 700 | 0.756 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.1%) | 0.0% | 700 |
| fu_audio_manual_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_manual_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_manualw_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_manualw_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_mfull_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_mfull_lgbm-asrtest | 700 | 0.756 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.1%) | 0.0% | 700 |
| fu_audio_mfull_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_mfull_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_st_lgbm | 700 | 0.777 | same interruptions as 700 ms | 698 (695–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_st_lr | 700 | 0.836 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_asrp_ft | 700 | 0.815 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.0%) | 0.1% | 700 |
| fu_late_audio_asr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_audio_asrp | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_audio_asrp_ft | 700 | 0.811 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.8%–32.0%) | 0.0% | 700 |
| fu_late_audio_asrp_st | 700 | 0.808 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.8%–32.0%) | 0.0% | 700 |
| fu_late_audio_asrp_st_ft | 700 | 0.811 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.8%–32.0%) | 0.0% | 700 |
| fu_late_audio_ft | 700 | 0.815 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_audio_st | 700 | 0.784 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_manual_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_manual_text_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_manualw_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_mfull_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_mfull_text_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lgbm-ami_headset | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lgbm_text-ami_headset | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lr-ami_headset | 700 | 0.871 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lr_text-ami_headset | 700 | 0.744 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| rf-ami_headset | 700 | 0.661 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_amionly_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_amionly_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_frozen_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_main_s0 | 700 | 0.953 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_main_s1 | 700 | 0.982 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_n1000_s0 | 700 | 0.986 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_n1000_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_n2000_s0 | 700 | 0.972 | same interruptions as 700 ms | 698 (696–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_n2000_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_n500_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_n500_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_s0 | 700 | 0.893 | same interruptions as 700 ms | 698 (695–700) | 700 | 28.7% (25.8%–32.0%) | 0.1% | 700 |
| smartturn_ft_whisper_amionly_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_v3 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_asr_text_lr | 1500 | 0.217 | same interruptions as 700 ms | 797 (699–872) | 200 | 31.6% (28.0%–34.8%) | 27.2% | 656 |
| fu_asrp_text_lr | 1500 | 0.209 | same interruptions as 700 ms | 781 (705–846) | 200 | 32.3% (28.2%–35.8%) | 28.0% | 645 |
| fu_asrp_text_meta_lr | 1500 | 0.197 | same interruptions as 700 ms | 772 (649–881) | 200 | 32.0% (27.2%–36.5%) | 27.8% | 650 |
| fu_audio_asr_lgbm | 1500 | 0.217 | same interruptions as 700 ms | 734 (655–798) | 200 | 31.4% (27.8%–35.6%) | 27.1% | 659 |
| fu_audio_asr_lr | 1500 | 0.206 | same interruptions as 700 ms | 745 (667–815) | 200 | 31.7% (28.1%–35.7%) | 27.4% | 654 |
| fu_audio_asr_st_lr | 1500 | 0.216 | same interruptions as 700 ms | 739 (665–796) | 200 | 31.8% (28.3%–35.8%) | 27.6% | 653 |
| fu_audio_asrp_lgbm | 1500 | 0.221 | same interruptions as 700 ms | 725 (639–803) | 200 | 31.1% (27.7%–34.5%) | 26.8% | 664 |
| fu_audio_asrp_lr | 1500 | 0.201 | same interruptions as 700 ms | 752 (679–813) | 200 | 31.4% (27.8%–35.2%) | 27.1% | 659 |
| fu_audio_asrp_st_lgbm | 1500 | 0.221 | same interruptions as 700 ms | 708 (628–774) | 200 | 30.6% (26.9%–34.5%) | 26.3% | 670 |
| fu_audio_asrp_st_lr | 1500 | 0.212 | same interruptions as 700 ms | 732 (655–795) | 200 | 31.5% (27.6%–35.5%) | 27.3% | 657 |
| fu_audio_asrp_st_meta_lr | 1500 | 0.210 | same interruptions as 700 ms | 725 (631–802) | 200 | 31.4% (27.4%–35.9%) | 27.1% | 659 |
| fu_audio_lgbm | 1500 | 0.222 | same interruptions as 700 ms | 761 (680–816) | 200 | 30.7% (26.9%–35.4%) | 26.2% | 669 |
| fu_audio_lr | 1500 | 0.215 | same interruptions as 700 ms | 828 (749–890) | 200 | 30.3% (26.2%–35.1%) | 25.7% | 676 |
| fu_audio_manual_lgbm | 1500 | 0.202 | same interruptions as 700 ms | 621 (546–688) | 200 | 31.7% (27.2%–35.4%) | 27.7% | 655 |
| fu_audio_manual_lgbm-asrtest | 1500 | 0.245 | same interruptions as 700 ms | 814 (737–895) | 200 | 30.6% (25.8%–34.4%) | 26.3% | 671 |
| fu_audio_manual_lr | 1500 | 0.215 | same interruptions as 700 ms | 659 (566–743) | 200 | 31.5% (27.5%–35.1%) | 27.3% | 658 |
| fu_audio_manual_lr-asrtest | 1500 | 0.260 | same interruptions as 700 ms | 810 (725–894) | 200 | 30.5% (26.6%–33.7%) | 26.1% | 672 |
| fu_audio_manualw_lr | 1500 | 0.187 | same interruptions as 700 ms | 681 (596–772) | 200 | 30.2% (26.6%–33.0%) | 25.9% | 678 |
| fu_audio_manualw_lr-asrtest | 1500 | 0.187 | same interruptions as 700 ms | 681 (596–772) | 200 | 30.2% (26.6%–33.0%) | 25.9% | 678 |
| fu_audio_mfull_lgbm | 1500 | 0.202 | same interruptions as 700 ms | 621 (546–688) | 200 | 31.7% (27.2%–35.4%) | 27.7% | 655 |
| fu_audio_mfull_lgbm-asrtest | 1500 | 0.245 | same interruptions as 700 ms | 814 (737–895) | 200 | 30.6% (25.8%–34.4%) | 26.3% | 671 |
| fu_audio_mfull_lr | 1500 | 0.215 | same interruptions as 700 ms | 659 (566–743) | 200 | 31.5% (27.5%–35.1%) | 27.3% | 658 |
| fu_audio_mfull_lr-asrtest | 1500 | 0.260 | same interruptions as 700 ms | 810 (725–894) | 200 | 30.5% (26.6%–33.7%) | 26.1% | 672 |
| fu_audio_st_lgbm | 1500 | 0.223 | same interruptions as 700 ms | 714 (646–765) | 200 | 31.1% (26.8%–36.1%) | 26.7% | 663 |
| fu_audio_st_lr | 1500 | 0.225 | same interruptions as 700 ms | 817 (738–881) | 200 | 30.2% (26.3%–34.7%) | 25.6% | 677 |
| fu_late_asrp_ft | 1500 | 0.356 | same interruptions as 700 ms | 592 (498–676) | 200 | 32.8% (27.2%–39.6%) | 29.0% | 638 |
| fu_late_audio_asr | 1500 | 0.340 | same interruptions as 700 ms | 730 (642–800) | 200 | 30.2% (26.5%–34.0%) | 25.8% | 677 |
| fu_late_audio_asrp | 1500 | 0.345 | same interruptions as 700 ms | 728 (652–802) | 200 | 29.9% (26.4%–33.7%) | 25.4% | 682 |
| fu_late_audio_asrp_ft | 1500 | 0.351 | same interruptions as 700 ms | 605 (506–692) | 200 | 32.2% (26.8%–38.8%) | 28.3% | 646 |
| fu_late_audio_asrp_st | 1500 | 0.348 | same interruptions as 700 ms | 716 (634–782) | 200 | 30.3% (26.5%–34.5%) | 26.0% | 675 |
| fu_late_audio_asrp_st_ft | 1500 | 0.352 | same interruptions as 700 ms | 605 (506–695) | 200 | 32.2% (26.7%–38.8%) | 28.3% | 647 |
| fu_late_audio_ft | 1500 | 0.360 | same interruptions as 700 ms | 652 (552–737) | 200 | 32.0% (26.2%–39.4%) | 28.0% | 649 |
| fu_late_audio_st | 1500 | 0.347 | same interruptions as 700 ms | 757 (671–818) | 200 | 30.6% (26.6%–35.1%) | 26.2% | 671 |
| fu_manual_text_lr | 1500 | 0.230 | same interruptions as 700 ms | 683 (611–750) | 200 | 30.5% (27.1%–33.8%) | 26.3% | 673 |
| fu_manual_text_lr-asrtest | 1500 | 0.247 | same interruptions as 700 ms | 832 (756–901) | 200 | 30.7% (26.6%–34.2%) | 26.3% | 669 |
| fu_manualw_text_lr | 1500 | 0.192 | same interruptions as 700 ms | 670 (590–759) | 200 | 30.8% (27.3%–33.7%) | 26.7% | 667 |
| fu_mfull_text_lr | 1500 | 0.230 | same interruptions as 700 ms | 683 (611–750) | 200 | 30.5% (27.1%–33.8%) | 26.3% | 673 |
| fu_mfull_text_lr-asrtest | 1500 | 0.247 | same interruptions as 700 ms | 832 (756–901) | 200 | 30.7% (26.6%–34.2%) | 26.3% | 669 |
| lgbm-ami_headset | 1500 | 0.230 | same interruptions as 700 ms | 946 (882–1005) | 1500 | 31.4% (29.0%–33.6%) | 26.9% | 659 |
| lgbm_text-ami_headset | 1500 | 0.243 | same interruptions as 700 ms | 708 (635–768) | 200 | 30.8% (27.5%–34.4%) | 26.3% | 668 |
| lr-ami_headset | 1500 | 0.225 | same interruptions as 700 ms | 819 (743–907) | 200 | 30.0% (25.8%–33.5%) | 25.4% | 680 |
| lr_text-ami_headset | 1500 | 0.230 | same interruptions as 700 ms | 676 (595–764) | 200 | 31.8% (27.9%–35.4%) | 27.7% | 652 |
| rf-ami_headset | 1500 | 0.283 | same interruptions as 700 ms | 843 (765–917) | 200 | 32.6% (28.9%–36.2%) | 28.2% | 640 |
| smartturn_ft_amionly_s0 | 1500 | 0.429 | same interruptions as 700 ms | 592 (506–683) | 200 | 33.5% (26.7%–41.8%) | 29.7% | 627 |
| smartturn_ft_amionly_s1 | 1500 | 0.619 | same interruptions as 700 ms | 583 (491–659) | 200 | 33.3% (26.5%–41.2%) | 29.5% | 630 |
| smartturn_ft_frozen_s0 | 1500 | 0.405 | same interruptions as 700 ms | 627 (548–698) | 200 | 33.6% (28.2%–40.2%) | 29.7% | 626 |
| smartturn_ft_main_s0 | 1500 | 0.394 | same interruptions as 700 ms | 625 (524–711) | 200 | 33.1% (26.2%–42.1%) | 29.3% | 633 |
| smartturn_ft_main_s1 | 1500 | 0.157 | same interruptions as 700 ms | 585 (504–654) | 200 | 35.4% (27.3%–44.8%) | 31.8% | 599 |
| smartturn_ft_n1000_s0 | 1500 | 0.548 | same interruptions as 700 ms | 683 (539–803) | 200 | 34.6% (26.8%–45.8%) | 30.7% | 611 |
| smartturn_ft_n1000_s1 | 1500 | 0.466 | same interruptions as 700 ms | 728 (616–823) | 200 | 34.0% (26.9%–43.9%) | 29.7% | 620 |
| smartturn_ft_n2000_s0 | 1500 | 0.251 | same interruptions as 700 ms | 578 (483–656) | 200 | 34.1% (27.1%–44.0%) | 30.5% | 619 |
| smartturn_ft_n2000_s1 | 1500 | 0.211 | same interruptions as 700 ms | 607 (509–693) | 200 | 34.2% (27.2%–43.3%) | 30.5% | 617 |
| smartturn_ft_n500_s0 | 1500 | 0.271 | same interruptions as 700 ms | 690 (548–810) | 200 | 33.9% (26.8%–42.5%) | 30.1% | 622 |
| smartturn_ft_n500_s1 | 1500 | 0.260 | same interruptions as 700 ms | 728 (624–809) | 200 | 32.8% (28.3%–38.6%) | 29.0% | 638 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 1500 | 0.426 | same interruptions as 700 ms | 667 (565–758) | 200 | 32.4% (26.6%–39.6%) | 28.2% | 644 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.388 | same interruptions as 700 ms | 612 (515–691) | 200 | 32.6% (25.6%–41.3%) | 28.5% | 640 |
| smartturn_ft_whisper_amionly_s1 | 1500 | 0.561 | same interruptions as 700 ms | 576 (477–657) | 200 | 35.7% (27.8%–46.5%) | 32.2% | 595 |
| smartturn_v3 | 1500 | 0.873 | same interruptions as 700 ms | 1030 (957–1093) | 1500 | 32.0% (28.6%–35.5%) | 27.4% | 650 |
| fu_asr_text_lr | 1500 | 0.232 | same latency as 700 ms | 861 (748–944) | 1500 | 27.9% (24.6%–30.7%) | 23.1% | 715 |
| fu_asrp_text_lr | 1500 | 0.209 | same latency as 700 ms | 781 (705–846) | 200 | 32.7% (28.5%–36.1%) | 28.4% | 640 |
| fu_asrp_text_meta_lr | 1500 | 0.195 | same latency as 700 ms | 736 (623–841) | 200 | 33.6% (28.6%–38.2%) | 29.6% | 626 |
| fu_audio_asr_lgbm | 1500 | 0.231 | same latency as 700 ms | 768 (676–837) | 200 | 28.6% (25.5%–32.6%) | 24.1% | 701 |
| fu_audio_asr_lr | 1500 | 0.214 | same latency as 700 ms | 821 (736–886) | 200 | 28.9% (25.6%–32.8%) | 24.3% | 696 |
| fu_audio_asr_st_lr | 1500 | 0.225 | same latency as 700 ms | 770 (690–831) | 200 | 29.9% (26.7%–33.7%) | 25.5% | 681 |
| fu_audio_asrp_lgbm | 1500 | 0.226 | same latency as 700 ms | 745 (657–819) | 200 | 30.0% (26.6%–33.3%) | 25.5% | 681 |
| fu_audio_asrp_lr | 1500 | 0.203 | same latency as 700 ms | 763 (687–825) | 200 | 30.4% (26.8%–34.2%) | 26.0% | 674 |
| fu_audio_asrp_st_lgbm | 1500 | 0.232 | same latency as 700 ms | 743 (657–819) | 200 | 28.9% (25.4%–32.7%) | 24.4% | 696 |
| fu_audio_asrp_st_lr | 1500 | 0.215 | same latency as 700 ms | 750 (674–812) | 200 | 30.4% (26.3%–34.3%) | 25.9% | 675 |
| fu_audio_asrp_st_meta_lr | 1500 | 0.214 | same latency as 700 ms | 741 (642–822) | 200 | 30.2% (26.4%–34.6%) | 25.8% | 676 |
| fu_audio_lgbm | 1500 | 0.215 | same latency as 700 ms | 741 (661–799) | 200 | 32.0% (28.0%–37.0%) | 27.6% | 649 |
| fu_audio_lr | 1500 | 0.207 | same latency as 700 ms | 777 (692–837) | 200 | 33.2% (28.7%–38.4%) | 29.0% | 632 |
| fu_audio_manual_lgbm | 1500 | 0.248 | same latency as 700 ms | 750 (652–836) | 200 | 25.1% (21.8%–27.7%) | 20.2% | 769 |
| fu_audio_manual_lgbm-asrtest | 1500 | 0.240 | same latency as 700 ms | 788 (707–868) | 200 | 31.9% (26.9%–35.8%) | 27.8% | 651 |
| fu_audio_manual_lr | 1500 | 0.274 | same latency as 700 ms | 768 (672–854) | 200 | 24.1% (21.5%–26.5%) | 19.1% | 792 |
| fu_audio_manual_lr-asrtest | 1500 | 0.262 | same latency as 700 ms | 821 (731–909) | 200 | 30.3% (26.3%–33.5%) | 25.9% | 676 |
| fu_audio_manualw_lr | 1500 | 0.222 | same latency as 700 ms | 759 (664–849) | 200 | 24.8% (22.0%–27.1%) | 19.8% | 775 |
| fu_audio_manualw_lr-asrtest | 1500 | 0.222 | same latency as 700 ms | 759 (664–849) | 200 | 24.8% (22.0%–27.1%) | 19.8% | 775 |
| fu_audio_mfull_lgbm | 1500 | 0.248 | same latency as 700 ms | 750 (652–836) | 200 | 25.1% (21.8%–27.7%) | 20.2% | 769 |
| fu_audio_mfull_lgbm-asrtest | 1500 | 0.240 | same latency as 700 ms | 788 (707–868) | 200 | 31.9% (26.9%–35.8%) | 27.8% | 651 |
| fu_audio_mfull_lr | 1500 | 0.274 | same latency as 700 ms | 768 (672–854) | 200 | 24.1% (21.5%–26.5%) | 19.1% | 792 |
| fu_audio_mfull_lr-asrtest | 1500 | 0.262 | same latency as 700 ms | 821 (731–909) | 200 | 30.3% (26.3%–33.5%) | 25.9% | 676 |
| fu_audio_st_lgbm | 1500 | 0.223 | same latency as 700 ms | 714 (646–765) | 200 | 31.1% (26.8%–36.1%) | 26.7% | 663 |
| fu_audio_st_lr | 1500 | 0.205 | same latency as 700 ms | 701 (632–757) | 200 | 35.8% (31.3%–40.9%) | 31.9% | 594 |
| fu_late_asrp_ft | 1500 | 0.393 | same latency as 700 ms | 670 (552–772) | 200 | 28.0% (23.2%–34.2%) | 23.6% | 712 |
| fu_late_audio_asr | 1500 | 0.357 | same latency as 700 ms | 774 (697–841) | 200 | 28.1% (24.6%–31.9%) | 23.4% | 711 |
| fu_late_audio_asrp | 1500 | 0.354 | same latency as 700 ms | 745 (667–817) | 200 | 28.6% (25.1%–32.3%) | 23.9% | 702 |
| fu_late_audio_asrp_ft | 1500 | 0.396 | same latency as 700 ms | 712 (602–808) | 200 | 26.5% (22.3%–31.7%) | 21.8% | 740 |
| fu_late_audio_asrp_st | 1500 | 0.343 | same latency as 700 ms | 705 (626–763) | 200 | 31.0% (27.2%–35.2%) | 26.8% | 664 |
| fu_late_audio_asrp_st_ft | 1500 | 0.393 | same latency as 700 ms | 708 (602–798) | 200 | 26.8% (22.6%–32.2%) | 22.2% | 734 |
| fu_late_audio_ft | 1500 | 0.402 | same latency as 700 ms | 719 (608–812) | 200 | 26.0% (21.4%–31.8%) | 21.3% | 748 |
| fu_late_audio_st | 1500 | 0.335 | same latency as 700 ms | 725 (649–779) | 200 | 33.0% (28.9%–37.8%) | 28.8% | 635 |
| fu_manual_text_lr | 1500 | 0.248 | same latency as 700 ms | 759 (674–826) | 200 | 25.2% (22.5%–27.9%) | 20.3% | 766 |
| fu_manual_text_lr-asrtest | 1500 | 0.240 | same latency as 700 ms | 785 (715–850) | 200 | 33.9% (29.4%–38.0%) | 29.7% | 622 |
| fu_manualw_text_lr | 1500 | 0.226 | same latency as 700 ms | 759 (679–845) | 200 | 25.2% (22.3%–27.7%) | 20.3% | 765 |
| fu_mfull_text_lr | 1500 | 0.248 | same latency as 700 ms | 759 (674–826) | 200 | 25.2% (22.5%–27.9%) | 20.3% | 766 |
| fu_mfull_text_lr-asrtest | 1500 | 0.240 | same latency as 700 ms | 785 (715–850) | 200 | 33.9% (29.4%–38.0%) | 29.7% | 622 |
| lgbm-ami_headset | 1500 | 0.204 | same latency as 700 ms | 661 (596–734) | 200 | 46.5% (43.4%–49.2%) | 43.5% | 478 |
| lgbm_text-ami_headset | 1500 | 0.247 | same latency as 700 ms | 714 (642–775) | 200 | 30.0% (26.8%–33.6%) | 25.5% | 680 |
| lr-ami_headset | 1500 | 0.214 | same latency as 700 ms | 777 (690–867) | 200 | 32.8% (28.4%–36.5%) | 28.6% | 637 |
| lr_text-ami_headset | 1500 | 0.267 | same latency as 700 ms | 750 (658–841) | 200 | 26.6% (23.4%–29.4%) | 21.9% | 737 |
| rf-ami_headset | 1500 | 0.262 | same latency as 700 ms | 734 (671–801) | 200 | 38.3% (34.3%–42.1%) | 34.6% | 563 |
| smartturn_ft_amionly_s0 | 1500 | 0.552 | same latency as 700 ms | 723 (631–810) | 200 | 25.2% (20.2%–32.0%) | 20.2% | 765 |
| smartturn_ft_amionly_s1 | 1500 | 0.758 | same latency as 700 ms | 712 (600–800) | 200 | 25.8% (20.9%–31.8%) | 21.0% | 752 |
| smartturn_ft_frozen_s0 | 1500 | 0.467 | same latency as 700 ms | 721 (636–788) | 200 | 28.3% (23.7%–33.6%) | 23.8% | 706 |
| smartturn_ft_main_s0 | 1500 | 0.442 | same latency as 700 ms | 674 (565–764) | 200 | 29.3% (23.2%–37.1%) | 24.9% | 691 |
| smartturn_ft_main_s1 | 1500 | 0.201 | same latency as 700 ms | 634 (548–708) | 200 | 31.5% (24.1%–40.5%) | 27.4% | 657 |
| smartturn_ft_n1000_s0 | 1500 | 0.575 | same latency as 700 ms | 716 (573–839) | 200 | 32.7% (25.1%–43.4%) | 28.5% | 640 |
| smartturn_ft_n1000_s1 | 1500 | 0.420 | same latency as 700 ms | 647 (532–744) | 200 | 40.3% (32.9%–50.5%) | 36.8% | 539 |
| smartturn_ft_n2000_s0 | 1500 | 0.329 | same latency as 700 ms | 685 (572–772) | 200 | 28.6% (22.4%–37.6%) | 24.4% | 701 |
| smartturn_ft_n2000_s1 | 1500 | 0.260 | same latency as 700 ms | 670 (559–758) | 200 | 31.6% (24.9%–40.2%) | 27.7% | 656 |
| smartturn_ft_n500_s0 | 1500 | 0.161 | same latency as 700 ms | 621 (485–736) | 200 | 39.0% (31.4%–48.4%) | 36.0% | 554 |
| smartturn_ft_n500_s1 | 1500 | 0.300 | same latency as 700 ms | 752 (651–837) | 200 | 31.6% (27.2%–37.4%) | 27.6% | 656 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 1500 | 0.455 | same latency as 700 ms | 723 (614–818) | 200 | 29.7% (24.6%–36.1%) | 25.2% | 684 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.488 | same latency as 700 ms | 725 (615–808) | 200 | 26.9% (21.4%–33.9%) | 22.2% | 732 |
| smartturn_ft_whisper_amionly_s1 | 1500 | 0.667 | same latency as 700 ms | 683 (570–772) | 200 | 29.8% (22.8%–39.0%) | 25.5% | 683 |
| smartturn_v3 | 1500 | 0.422 | same latency as 700 ms | 679 (627–725) | 200 | 53.1% (48.5%–57.8%) | 50.9% | 422 |

![latency vs interruptions](eval_ami_headset_bobsim_no_floor_taken.png)
