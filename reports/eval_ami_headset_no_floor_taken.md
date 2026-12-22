# Evaluation: `data/manifests/ami_headset.parquet`, split `test`

8201 examples, 7.1% shifts. Holds with known pause_ms: 7617/7617 (0 excluded from interruption rates).

Dropped 1513 examples whose clip contains the next speaker (`--drop-leak`). Subset `reason != 'floor_taken'`: kept 15932/19887 examples (val and test). Brackets: 95% bootstrap interval, 1000 resamples of whole speakers; test has 16 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| fu_asrp_text_lr | 100.0% | 0.706 (0.667–0.746) | 0.651 | 0.227 | 0.084 | 0.234 | val |
| fu_asrp_text_meta_lr | 100.0% | 0.704 (0.665–0.745) | 0.659 | 0.216 | 0.077 | 0.189 | val |
| fu_asr_text_lr | 100.0% | 0.693 (0.649–0.737) | 0.639 | 0.207 | 0.083 | 0.199 | val |
| fu_audio_asr_lgbm | 100.0% | 0.731 (0.695–0.766) | 0.667 | 0.233 | 0.076 | 0.200 | val |
| fu_audio_asr_lr | 100.0% | 0.723 (0.683–0.760) | 0.671 | 0.238 | 0.080 | 0.200 | val |
| fu_audio_asrp_lgbm | 100.0% | 0.737 (0.701–0.774) | 0.668 | 0.230 | 0.079 | 0.205 | val |
| fu_audio_asrp_lr | 100.0% | 0.731 (0.693–0.766) | 0.675 | 0.224 | 0.082 | 0.178 | val |
| fu_audio_asrp_st_lgbm | 100.0% | 0.744 (0.714–0.780) | 0.673 | 0.219 | 0.081 | 0.182 | val |
| fu_audio_asrp_st_lr | 100.0% | 0.736 (0.702–0.770) | 0.667 | 0.214 | 0.086 | 0.169 | val |
| fu_audio_asrp_st_meta_lr | 100.0% | 0.731 (0.701–0.765) | 0.675 | 0.223 | 0.081 | 0.170 | val |
| fu_audio_asr_st_lr | 100.0% | 0.732 (0.699–0.765) | 0.669 | 0.217 | 0.085 | 0.174 | val |
| fu_audio_lgbm | 100.0% | 0.725 (0.691–0.761) | 0.662 | 0.205 | 0.077 | 0.180 | val |
| fu_audio_lr | 100.0% | 0.718 (0.680–0.754) | 0.671 | 0.228 | 0.079 | 0.189 | val |
| fu_audio_manual_lgbm | 100.0% | 0.764 (0.729–0.800) | 0.705 | 0.254 | 0.076 | 0.186 | val |
| fu_audio_manual_lgbm-asrtest | 100.0% | 0.716 (0.677–0.755) | 0.663 | 0.225 | 0.079 | 0.197 | val |
| fu_audio_manual_lr | 100.0% | 0.751 (0.716–0.788) | 0.687 | 0.239 | 0.078 | 0.195 | val |
| fu_audio_manual_lr-asrtest | 100.0% | 0.716 (0.678–0.755) | 0.662 | 0.233 | 0.082 | 0.228 | val |
| fu_audio_manualw_lr | 100.0% | 0.750 (0.714–0.790) | 0.687 | 0.240 | 0.078 | 0.164 | val |
| fu_audio_manualw_lr-asrtest | 100.0% | 0.750 (0.714–0.790) | 0.687 | 0.240 | 0.078 | 0.164 | val |
| fu_audio_mfull_lgbm | 100.0% | 0.764 (0.729–0.800) | 0.705 | 0.254 | 0.076 | 0.186 | val |
| fu_audio_mfull_lgbm-asrtest | 100.0% | 0.716 (0.677–0.755) | 0.663 | 0.225 | 0.079 | 0.197 | val |
| fu_audio_mfull_lr | 100.0% | 0.751 (0.716–0.788) | 0.687 | 0.239 | 0.078 | 0.195 | val |
| fu_audio_mfull_lr-asrtest | 100.0% | 0.716 (0.678–0.755) | 0.662 | 0.233 | 0.082 | 0.228 | val |
| fu_audio_st_lgbm | 100.0% | 0.738 (0.713–0.768) | 0.681 | 0.228 | 0.080 | 0.193 | val |
| fu_audio_st_lr | 100.0% | 0.730 (0.700–0.762) | 0.673 | 0.225 | 0.084 | 0.189 | val |
| fu_late_asrp_ft | 100.0% | 0.796 (0.773–0.827) | 0.722 | 0.252 | 0.118 | 0.298 | val |
| fu_late_audio_asr | 100.0% | 0.739 (0.698–0.778) | 0.673 | 0.232 | 0.115 | 0.308 | val |
| fu_late_audio_asrp | 100.0% | 0.745 (0.707–0.781) | 0.688 | 0.232 | 0.115 | 0.289 | val |
| fu_late_audio_asrp_ft | 100.0% | 0.799 (0.775–0.829) | 0.722 | 0.256 | 0.116 | 0.301 | val |
| fu_late_audio_asrp_st | 100.0% | 0.750 (0.723–0.780) | 0.677 | 0.217 | 0.116 | 0.273 | val |
| fu_late_audio_asrp_st_ft | 100.0% | 0.798 (0.774–0.828) | 0.727 | 0.269 | 0.116 | 0.331 | val |
| fu_late_audio_ft | 100.0% | 0.797 (0.774–0.828) | 0.726 | 0.268 | 0.117 | 0.332 | val |
| fu_late_audio_st | 100.0% | 0.731 (0.708–0.761) | 0.667 | 0.224 | 0.118 | 0.311 | val |
| fu_manual_text_lr | 100.0% | 0.747 (0.711–0.785) | 0.683 | 0.248 | 0.077 | 0.229 | val |
| fu_manual_text_lr-asrtest | 100.0% | 0.692 (0.649–0.739) | 0.639 | 0.209 | 0.083 | 0.228 | val |
| fu_manualw_text_lr | 100.0% | 0.749 (0.710–0.791) | 0.678 | 0.224 | 0.081 | 0.161 | val |
| fu_mfull_text_lr | 100.0% | 0.747 (0.711–0.785) | 0.683 | 0.248 | 0.077 | 0.229 | val |
| fu_mfull_text_lr-asrtest | 100.0% | 0.692 (0.649–0.739) | 0.639 | 0.209 | 0.083 | 0.228 | val |
| lgbm | 100.0% | 0.725 (0.691–0.761) | 0.662 | 0.205 | 0.077 | 0.180 | val |
| lgbm_text | 100.0% | 0.753 (0.716–0.790) | 0.688 | 0.228 | 0.076 | 0.174 | val |
| lr | 100.0% | 0.718 (0.680–0.754) | 0.671 | 0.228 | 0.079 | 0.189 | val |
| lr_text | 100.0% | 0.742 (0.707–0.779) | 0.683 | 0.233 | 0.080 | 0.196 | val |
| rf | 100.0% | 0.735 (0.702–0.770) | 0.670 | 0.208 | 0.080 | 0.180 | val |
| smartturn_ft_amionly_s0 | 100.0% | 0.803 (0.773–0.836) | 0.739 | 0.287 | 0.158 | 0.431 | val |
| smartturn_ft_amionly_s1 | 100.0% | 0.793 (0.767–0.824) | 0.728 | 0.259 | 0.260 | 0.556 | val |
| smartturn_ft_frozen_s0 | 100.0% | 0.783 (0.760–0.809) | 0.718 | 0.273 | 0.120 | 0.333 | val |
| smartturn_ft_main_s0 | 100.0% | 0.792 (0.770–0.823) | 0.718 | 0.251 | 0.126 | 0.260 | val |
| smartturn_ft_main_s1 | 100.0% | 0.775 (0.747–0.807) | 0.706 | 0.237 | 0.119 | 0.104 | val |
| smartturn_ft_n1000_s0 | 100.0% | 0.770 (0.742–0.805) | 0.704 | 0.246 | 0.145 | 0.244 | val |
| smartturn_ft_n1000_s1 | 100.0% | 0.763 (0.741–0.794) | 0.698 | 0.243 | 0.084 | 0.116 | val |
| smartturn_ft_n2000_s0 | 100.0% | 0.792 (0.763–0.824) | 0.720 | 0.252 | 0.122 | 0.181 | val |
| smartturn_ft_n2000_s1 | 100.0% | 0.781 (0.756–0.810) | 0.721 | 0.268 | 0.143 | 0.194 | val |
| smartturn_ft_n500_s0 | 100.0% | 0.758 (0.736–0.789) | 0.706 | 0.232 | 0.147 | 0.044 | val |
| smartturn_ft_n500_s1 | 100.0% | 0.774 (0.753–0.800) | 0.704 | 0.243 | 0.198 | 0.143 | val |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 100.0% | 0.770 (0.742–0.806) | 0.702 | 0.265 | 0.186 | 0.414 | val |
| smartturn_ft_whisper_amionly_s0 | 100.0% | 0.781 (0.749–0.820) | 0.718 | 0.265 | 0.169 | 0.320 | val |
| smartturn_ft_whisper_amionly_s1 | 100.0% | 0.789 (0.759–0.826) | 0.721 | 0.264 | 0.231 | 0.587 | val |
| smartturn_v3 | 100.0% | 0.625 (0.600–0.655) | 0.601 | 0.172 | 0.247 | 0.083 | val |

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
| fu_asr_text_lr | 700 | 0.833 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.8%–32.0%) | 0.1% | 700 |
| fu_asrp_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_asrp_text_meta_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asr_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asr_lr | 700 | 0.844 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asr_st_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asrp_lgbm | 700 | 0.684 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asrp_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asrp_st_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asrp_st_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_asrp_st_meta_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_lr | 700 | 0.851 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_manual_lgbm | 700 | 0.584 | same interruptions as 700 ms | 698 (695–700) | 700 | 28.7% (25.8%–32.0%) | 0.1% | 700 |
| fu_audio_manual_lgbm-asrtest | 700 | 0.584 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_manual_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_manual_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_manualw_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_manualw_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_mfull_lgbm | 700 | 0.584 | same interruptions as 700 ms | 698 (695–700) | 700 | 28.7% (25.8%–32.0%) | 0.1% | 700 |
| fu_audio_mfull_lgbm-asrtest | 700 | 0.584 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_mfull_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_mfull_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_st_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_audio_st_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_asrp_ft | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_audio_asr | 700 | 0.842 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_audio_asrp | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_audio_asrp_ft | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_audio_asrp_st | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_audio_asrp_st_ft | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_audio_ft | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_late_audio_st | 700 | 0.847 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_manual_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_manual_text_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_manualw_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_mfull_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| fu_mfull_text_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lgbm_text | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lr | 700 | 0.851 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| lr_text | 700 | 0.797 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| rf | 700 | 0.651 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_amionly_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_amionly_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_frozen_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_main_s0 | 700 | 0.940 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_n1000_s0 | 700 | 0.988 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_n1000_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_n2000_s0 | 700 | 0.970 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.8%–32.1%) | 0.0% | 700 |
| smartturn_ft_n2000_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_n500_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_n500_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 700 | 0.905 | same interruptions as 700 ms | 683 (665–694) | 700 | 28.9% (25.9%–32.3%) | 0.3% | 697 |
| smartturn_ft_whisper_amionly_s0 | 700 | 0.893 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.8%–32.1%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.0%) | 0.0% | 700 |
| smartturn_v3 | 700 | 0.988 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.1%) | 0.1% | 699 |
| fu_asr_text_lr | 1500 | 0.218 | same interruptions as 700 ms | 792 (703–881) | 200 | 30.9% (26.1%–35.2%) | 26.5% | 667 |
| fu_asrp_text_lr | 1500 | 0.228 | same interruptions as 700 ms | 750 (672–827) | 200 | 31.5% (26.5%–35.6%) | 27.6% | 657 |
| fu_asrp_text_meta_lr | 1500 | 0.203 | same interruptions as 700 ms | 721 (629–798) | 200 | 31.7% (27.1%–35.9%) | 27.7% | 654 |
| fu_audio_asr_lgbm | 1500 | 0.202 | same interruptions as 700 ms | 710 (638–791) | 200 | 31.3% (28.1%–34.3%) | 27.1% | 661 |
| fu_audio_asr_lr | 1500 | 0.205 | same interruptions as 700 ms | 728 (638–810) | 200 | 30.1% (26.4%–33.4%) | 26.0% | 678 |
| fu_audio_asr_st_lr | 1500 | 0.205 | same interruptions as 700 ms | 674 (588–766) | 200 | 32.7% (28.5%–36.0%) | 28.7% | 640 |
| fu_audio_asrp_lgbm | 1500 | 0.215 | same interruptions as 700 ms | 694 (606–771) | 200 | 31.6% (28.0%–35.1%) | 27.6% | 655 |
| fu_audio_asrp_lr | 1500 | 0.211 | same interruptions as 700 ms | 699 (599–785) | 200 | 31.0% (26.9%–34.6%) | 27.0% | 665 |
| fu_audio_asrp_st_lgbm | 1500 | 0.218 | same interruptions as 700 ms | 643 (565–718) | 200 | 32.3% (28.7%–35.2%) | 28.5% | 646 |
| fu_audio_asrp_st_lr | 1500 | 0.212 | same interruptions as 700 ms | 665 (583–749) | 200 | 32.1% (28.1%–35.3%) | 28.2% | 649 |
| fu_audio_asrp_st_meta_lr | 1500 | 0.196 | same interruptions as 700 ms | 672 (576–762) | 200 | 32.7% (28.7%–36.2%) | 29.1% | 639 |
| fu_audio_lgbm | 1500 | 0.195 | same interruptions as 700 ms | 694 (606–774) | 200 | 32.5% (29.2%–35.6%) | 28.5% | 643 |
| fu_audio_lr | 1500 | 0.210 | same interruptions as 700 ms | 725 (627–813) | 200 | 30.1% (26.0%–33.9%) | 25.7% | 679 |
| fu_audio_manual_lgbm | 1500 | 0.193 | same interruptions as 700 ms | 625 (555–685) | 200 | 31.2% (27.5%–34.9%) | 27.3% | 661 |
| fu_audio_manual_lgbm-asrtest | 1500 | 0.204 | same interruptions as 700 ms | 730 (645–811) | 200 | 31.1% (27.3%–34.4%) | 27.2% | 663 |
| fu_audio_manual_lr | 1500 | 0.216 | same interruptions as 700 ms | 656 (575–729) | 200 | 30.8% (27.1%–34.4%) | 26.6% | 668 |
| fu_audio_manual_lr-asrtest | 1500 | 0.231 | same interruptions as 700 ms | 741 (662–817) | 200 | 30.3% (26.5%–33.7%) | 26.0% | 675 |
| fu_audio_manualw_lr | 1500 | 0.184 | same interruptions as 700 ms | 670 (590–750) | 200 | 29.6% (26.2%–32.3%) | 25.3% | 686 |
| fu_audio_manualw_lr-asrtest | 1500 | 0.184 | same interruptions as 700 ms | 670 (590–750) | 200 | 29.6% (26.2%–32.3%) | 25.3% | 686 |
| fu_audio_mfull_lgbm | 1500 | 0.193 | same interruptions as 700 ms | 625 (555–685) | 200 | 31.2% (27.5%–34.9%) | 27.3% | 661 |
| fu_audio_mfull_lgbm-asrtest | 1500 | 0.204 | same interruptions as 700 ms | 730 (645–811) | 200 | 31.1% (27.3%–34.4%) | 27.2% | 663 |
| fu_audio_mfull_lr | 1500 | 0.216 | same interruptions as 700 ms | 656 (575–729) | 200 | 30.8% (27.1%–34.4%) | 26.6% | 668 |
| fu_audio_mfull_lr-asrtest | 1500 | 0.231 | same interruptions as 700 ms | 741 (662–817) | 200 | 30.3% (26.5%–33.7%) | 26.0% | 675 |
| fu_audio_st_lgbm | 1500 | 0.213 | same interruptions as 700 ms | 647 (568–708) | 200 | 32.8% (28.3%–36.4%) | 29.0% | 638 |
| fu_audio_st_lr | 1500 | 0.211 | same interruptions as 700 ms | 670 (602–744) | 200 | 32.7% (28.2%–36.5%) | 28.7% | 639 |
| fu_late_asrp_ft | 1500 | 0.325 | same interruptions as 700 ms | 529 (445–603) | 200 | 34.6% (28.6%–40.9%) | 31.1% | 611 |
| fu_late_audio_asr | 1500 | 0.324 | same interruptions as 700 ms | 696 (619–783) | 200 | 31.2% (28.0%–34.2%) | 27.0% | 662 |
| fu_late_audio_asrp | 1500 | 0.328 | same interruptions as 700 ms | 670 (585–770) | 200 | 31.4% (28.0%–34.3%) | 27.3% | 659 |
| fu_late_audio_asrp_ft | 1500 | 0.317 | same interruptions as 700 ms | 514 (431–585) | 200 | 34.0% (28.2%–39.9%) | 30.4% | 621 |
| fu_late_audio_asrp_st | 1500 | 0.327 | same interruptions as 700 ms | 647 (577–729) | 200 | 33.0% (28.9%–35.7%) | 29.2% | 636 |
| fu_late_audio_asrp_st_ft | 1500 | 0.319 | same interruptions as 700 ms | 514 (430–587) | 200 | 34.1% (28.3%–39.9%) | 30.5% | 619 |
| fu_late_audio_ft | 1500 | 0.325 | same interruptions as 700 ms | 529 (444–600) | 200 | 33.6% (27.6%–40.0%) | 30.0% | 626 |
| fu_late_audio_st | 1500 | 0.323 | same interruptions as 700 ms | 670 (613–738) | 200 | 33.9% (29.5%–37.0%) | 30.2% | 622 |
| fu_manual_text_lr | 1500 | 0.230 | same interruptions as 700 ms | 683 (611–750) | 200 | 30.5% (27.1%–33.8%) | 26.3% | 673 |
| fu_manual_text_lr-asrtest | 1500 | 0.237 | same interruptions as 700 ms | 805 (725–888) | 200 | 31.2% (26.3%–35.8%) | 26.8% | 662 |
| fu_manualw_text_lr | 1500 | 0.192 | same interruptions as 700 ms | 670 (590–759) | 200 | 30.8% (27.3%–33.7%) | 26.7% | 667 |
| fu_mfull_text_lr | 1500 | 0.230 | same interruptions as 700 ms | 683 (611–750) | 200 | 30.5% (27.1%–33.8%) | 26.3% | 673 |
| fu_mfull_text_lr-asrtest | 1500 | 0.237 | same interruptions as 700 ms | 805 (725–888) | 200 | 31.2% (26.3%–35.8%) | 26.8% | 662 |
| lgbm | 1500 | 0.195 | same interruptions as 700 ms | 694 (606–774) | 200 | 32.5% (29.2%–35.6%) | 28.5% | 643 |
| lgbm_text | 1500 | 0.198 | same interruptions as 700 ms | 659 (586–724) | 200 | 30.8% (27.2%–34.4%) | 26.7% | 668 |
| lr | 1500 | 0.210 | same interruptions as 700 ms | 725 (627–813) | 200 | 30.1% (26.0%–33.9%) | 25.7% | 679 |
| lr_text | 1500 | 0.235 | same interruptions as 700 ms | 694 (609–769) | 200 | 30.3% (26.4%–34.1%) | 26.0% | 675 |
| rf | 1500 | 0.233 | same interruptions as 700 ms | 699 (602–774) | 200 | 30.8% (26.9%–35.4%) | 26.6% | 668 |
| smartturn_ft_amionly_s0 | 1500 | 0.369 | same interruptions as 700 ms | 503 (416–583) | 200 | 33.1% (25.9%–40.5%) | 29.4% | 633 |
| smartturn_ft_amionly_s1 | 1500 | 0.603 | same interruptions as 700 ms | 525 (444–599) | 200 | 33.1% (26.3%–40.0%) | 29.4% | 634 |
| smartturn_ft_frozen_s0 | 1500 | 0.284 | same interruptions as 700 ms | 541 (470–619) | 200 | 34.0% (28.7%–38.7%) | 30.5% | 620 |
| smartturn_ft_main_s0 | 1500 | 0.282 | same interruptions as 700 ms | 516 (430–589) | 200 | 35.2% (29.0%–42.1%) | 31.7% | 602 |
| smartturn_ft_main_s1 | 1500 | 0.144 | same interruptions as 700 ms | 527 (436–609) | 200 | 35.3% (28.1%–42.4%) | 31.9% | 601 |
| smartturn_ft_n1000_s0 | 1500 | 0.260 | same interruptions as 700 ms | 576 (474–655) | 200 | 34.8% (28.0%–43.5%) | 31.2% | 609 |
| smartturn_ft_n1000_s1 | 1500 | 0.135 | same interruptions as 700 ms | 610 (513–681) | 200 | 33.1% (28.4%–38.4%) | 29.5% | 633 |
| smartturn_ft_n2000_s0 | 1500 | 0.203 | same interruptions as 700 ms | 507 (420–579) | 200 | 35.3% (28.3%–43.6%) | 32.0% | 601 |
| smartturn_ft_n2000_s1 | 1500 | 0.137 | same interruptions as 700 ms | 503 (418–573) | 200 | 35.3% (29.3%–42.1%) | 32.0% | 601 |
| smartturn_ft_n500_s0 | 1500 | 0.101 | same interruptions as 700 ms | 570 (456–673) | 200 | 34.4% (29.2%–40.4%) | 31.0% | 614 |
| smartturn_ft_n500_s1 | 1500 | 0.235 | same interruptions as 700 ms | 590 (508–656) | 200 | 33.2% (29.2%–36.6%) | 29.8% | 631 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 1500 | 0.401 | same interruptions as 700 ms | 621 (509–705) | 200 | 31.1% (25.3%–38.6%) | 26.7% | 664 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.310 | same interruptions as 700 ms | 554 (464–627) | 200 | 33.2% (25.8%–42.3%) | 29.4% | 631 |
| smartturn_ft_whisper_amionly_s1 | 1500 | 0.522 | same interruptions as 700 ms | 496 (400–576) | 200 | 36.3% (27.8%–47.5%) | 33.0% | 588 |
| smartturn_v3 | 1500 | 0.490 | same interruptions as 700 ms | 923 (840–1007) | 1500 | 34.1% (28.7%–38.2%) | 30.0% | 619 |
| fu_asr_text_lr | 1500 | 0.233 | same latency as 700 ms | 843 (747–928) | 200 | 27.3% (23.2%–31.2%) | 22.4% | 725 |
| fu_asrp_text_lr | 1500 | 0.243 | same latency as 700 ms | 808 (724–886) | 200 | 28.4% (23.9%–32.0%) | 24.0% | 706 |
| fu_asrp_text_meta_lr | 1500 | 0.212 | same latency as 700 ms | 774 (680–852) | 200 | 28.1% (24.0%–31.9%) | 23.7% | 710 |
| fu_audio_asr_lgbm | 1500 | 0.226 | same latency as 700 ms | 799 (712–885) | 200 | 25.2% (22.8%–27.7%) | 20.3% | 765 |
| fu_audio_asr_lr | 1500 | 0.238 | same latency as 700 ms | 817 (715–903) | 200 | 24.9% (21.9%–27.8%) | 19.8% | 773 |
| fu_audio_asr_st_lr | 1500 | 0.238 | same latency as 700 ms | 765 (668–858) | 200 | 26.9% (23.6%–29.6%) | 22.1% | 732 |
| fu_audio_asrp_lgbm | 1500 | 0.261 | same latency as 700 ms | 805 (707–895) | 200 | 24.8% (22.1%–27.4%) | 20.0% | 774 |
| fu_audio_asrp_lr | 1500 | 0.247 | same latency as 700 ms | 817 (712–906) | 200 | 25.6% (22.4%–28.7%) | 20.9% | 757 |
| fu_audio_asrp_st_lgbm | 1500 | 0.272 | same latency as 700 ms | 770 (681–845) | 200 | 24.1% (21.4%–26.4%) | 19.1% | 791 |
| fu_audio_asrp_st_lr | 1500 | 0.243 | same latency as 700 ms | 757 (665–842) | 200 | 27.3% (24.0%–29.9%) | 22.9% | 725 |
| fu_audio_asrp_st_meta_lr | 1500 | 0.236 | same latency as 700 ms | 790 (685–880) | 200 | 26.0% (22.8%–28.9%) | 21.3% | 749 |
| fu_audio_lgbm | 1500 | 0.200 | same latency as 700 ms | 761 (676–836) | 200 | 28.6% (25.7%–31.4%) | 24.2% | 701 |
| fu_audio_lr | 1500 | 0.223 | same latency as 700 ms | 790 (682–883) | 200 | 27.8% (24.2%–31.4%) | 23.1% | 715 |
| fu_audio_manual_lgbm | 1500 | 0.228 | same latency as 700 ms | 723 (630–806) | 200 | 24.6% (22.0%–27.2%) | 19.7% | 780 |
| fu_audio_manual_lgbm-asrtest | 1500 | 0.223 | same latency as 700 ms | 821 (720–916) | 200 | 26.0% (22.9%–28.9%) | 21.4% | 748 |
| fu_audio_manual_lr | 1500 | 0.258 | same latency as 700 ms | 748 (656–830) | 200 | 25.1% (22.2%–27.7%) | 20.1% | 769 |
| fu_audio_manual_lr-asrtest | 1500 | 0.257 | same latency as 700 ms | 843 (748–925) | 200 | 24.8% (21.6%–27.7%) | 19.8% | 775 |
| fu_audio_manualw_lr | 1500 | 0.220 | same latency as 700 ms | 774 (680–875) | 200 | 24.4% (21.4%–26.8%) | 19.4% | 785 |
| fu_audio_manualw_lr-asrtest | 1500 | 0.220 | same latency as 700 ms | 774 (680–875) | 200 | 24.4% (21.4%–26.8%) | 19.4% | 785 |
| fu_audio_mfull_lgbm | 1500 | 0.228 | same latency as 700 ms | 723 (630–806) | 200 | 24.6% (22.0%–27.2%) | 19.7% | 780 |
| fu_audio_mfull_lgbm-asrtest | 1500 | 0.223 | same latency as 700 ms | 821 (720–916) | 200 | 26.0% (22.9%–28.9%) | 21.4% | 748 |
| fu_audio_mfull_lr | 1500 | 0.258 | same latency as 700 ms | 748 (656–830) | 200 | 25.1% (22.2%–27.7%) | 20.1% | 769 |
| fu_audio_mfull_lr-asrtest | 1500 | 0.257 | same latency as 700 ms | 843 (748–925) | 200 | 24.8% (21.6%–27.7%) | 19.8% | 775 |
| fu_audio_st_lgbm | 1500 | 0.249 | same latency as 700 ms | 774 (687–841) | 200 | 25.6% (22.2%–28.5%) | 20.9% | 757 |
| fu_audio_st_lr | 1500 | 0.244 | same latency as 700 ms | 774 (689–860) | 200 | 27.2% (23.6%–30.3%) | 22.4% | 726 |
| fu_late_asrp_ft | 1500 | 0.460 | same latency as 700 ms | 690 (565–786) | 200 | 23.6% (19.6%–27.7%) | 18.7% | 803 |
| fu_late_audio_asr | 1500 | 0.361 | same latency as 700 ms | 779 (686–870) | 200 | 26.1% (23.6%–28.6%) | 21.3% | 746 |
| fu_late_audio_asrp | 1500 | 0.370 | same latency as 700 ms | 781 (691–869) | 200 | 25.5% (23.0%–27.8%) | 20.8% | 758 |
| fu_late_audio_asrp_ft | 1500 | 0.462 | same latency as 700 ms | 703 (588–802) | 200 | 22.4% (19.0%–25.8%) | 17.3% | 829 |
| fu_late_audio_asrp_st | 1500 | 0.384 | same latency as 700 ms | 768 (679–846) | 200 | 25.0% (22.2%–27.3%) | 20.3% | 770 |
| fu_late_audio_asrp_st_ft | 1500 | 0.461 | same latency as 700 ms | 708 (588–807) | 200 | 22.3% (19.0%–25.6%) | 17.2% | 831 |
| fu_late_audio_ft | 1500 | 0.449 | same latency as 700 ms | 681 (570–771) | 200 | 23.5% (19.8%–27.4%) | 18.4% | 805 |
| fu_late_audio_st | 1500 | 0.367 | same latency as 700 ms | 781 (726–836) | 200 | 26.9% (23.6%–29.4%) | 22.4% | 732 |
| fu_manual_text_lr | 1500 | 0.248 | same latency as 700 ms | 759 (674–826) | 200 | 25.2% (22.5%–27.9%) | 20.3% | 766 |
| fu_manual_text_lr-asrtest | 1500 | 0.244 | same latency as 700 ms | 852 (766–940) | 1500 | 28.1% (24.0%–32.2%) | 23.4% | 710 |
| fu_manualw_text_lr | 1500 | 0.226 | same latency as 700 ms | 759 (679–845) | 200 | 25.2% (22.3%–27.7%) | 20.3% | 765 |
| fu_mfull_text_lr | 1500 | 0.248 | same latency as 700 ms | 759 (674–826) | 200 | 25.2% (22.5%–27.9%) | 20.3% | 766 |
| fu_mfull_text_lr-asrtest | 1500 | 0.244 | same latency as 700 ms | 852 (766–940) | 1500 | 28.1% (24.0%–32.2%) | 23.4% | 710 |
| lgbm | 1500 | 0.200 | same latency as 700 ms | 761 (676–836) | 200 | 28.6% (25.7%–31.4%) | 24.2% | 701 |
| lgbm_text | 1500 | 0.225 | same latency as 700 ms | 752 (668–823) | 200 | 25.2% (22.5%–27.9%) | 20.4% | 767 |
| lr | 1500 | 0.223 | same latency as 700 ms | 790 (682–883) | 200 | 27.8% (24.2%–31.4%) | 23.1% | 715 |
| lr_text | 1500 | 0.264 | same latency as 700 ms | 748 (654–833) | 200 | 26.5% (23.3%–29.4%) | 21.8% | 740 |
| rf | 1500 | 0.248 | same latency as 700 ms | 748 (647–827) | 200 | 27.5% (23.6%–31.8%) | 22.8% | 722 |
| smartturn_ft_amionly_s0 | 1500 | 0.637 | same latency as 700 ms | 730 (609–819) | 200 | 21.1% (17.1%–25.9%) | 15.8% | 857 |
| smartturn_ft_amionly_s1 | 1500 | 0.804 | same latency as 700 ms | 703 (599–780) | 200 | 22.4% (18.7%–26.0%) | 17.4% | 827 |
| smartturn_ft_frozen_s0 | 1500 | 0.418 | same latency as 700 ms | 696 (607–767) | 200 | 25.2% (21.7%–28.4%) | 20.5% | 765 |
| smartturn_ft_main_s0 | 1500 | 0.487 | same latency as 700 ms | 694 (574–783) | 200 | 23.8% (19.5%–28.4%) | 18.9% | 798 |
| smartturn_ft_main_s1 | 1500 | 0.302 | same latency as 700 ms | 676 (566–768) | 200 | 26.8% (21.4%–32.6%) | 22.3% | 734 |
| smartturn_ft_n1000_s0 | 1500 | 0.463 | same latency as 700 ms | 745 (614–843) | 200 | 24.6% (20.1%–31.1%) | 19.9% | 780 |
| smartturn_ft_n1000_s1 | 1500 | 0.224 | same latency as 700 ms | 741 (620–827) | 200 | 26.0% (22.3%–30.1%) | 21.4% | 748 |
| smartturn_ft_n2000_s0 | 1500 | 0.399 | same latency as 700 ms | 679 (555–776) | 200 | 25.7% (20.4%–32.2%) | 21.1% | 755 |
| smartturn_ft_n2000_s1 | 1500 | 0.450 | same latency as 700 ms | 757 (627–848) | 200 | 23.7% (19.5%–28.6%) | 18.7% | 800 |
| smartturn_ft_n500_s0 | 1500 | 0.138 | same latency as 700 ms | 618 (498–728) | 200 | 31.9% (26.7%–37.9%) | 28.1% | 651 |
| smartturn_ft_n500_s1 | 1500 | 0.548 | same latency as 700 ms | 723 (631–796) | 200 | 26.6% (23.6%–29.4%) | 22.4% | 737 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 1500 | 0.553 | same latency as 700 ms | 781 (655–883) | 200 | 23.1% (19.2%–28.3%) | 17.9% | 813 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.539 | same latency as 700 ms | 721 (607–807) | 200 | 22.6% (18.0%–28.6%) | 17.3% | 823 |
| smartturn_ft_whisper_amionly_s1 | 1500 | 0.730 | same latency as 700 ms | 688 (568–784) | 200 | 26.2% (19.9%–34.7%) | 21.4% | 745 |
| smartturn_v3 | 1500 | 0.216 | same latency as 700 ms | 763 (696–847) | 200 | 41.2% (35.3%–45.9%) | 38.1% | 530 |

![latency vs interruptions](eval_ami_headset_no_floor_taken.png)
