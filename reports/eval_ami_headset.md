# Evaluation: `data/manifests/ami_headset.parquet`, split `test`

10175 examples, 25.1% shifts. Holds with known pause_ms: 7617/7617 (0 excluded from interruption rates).

Dropped 1513 examples whose clip contains the next speaker (`--drop-leak`). Brackets: 95% bootstrap interval, 1000 resamples of whole speakers; test has 16 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| fu_asrp_text_lr | 100.0% | 0.675 (0.651–0.704) | 0.630 | 0.456 | 0.177 | 0.219 | val |
| fu_asrp_text_meta_lr | 100.0% | 0.694 (0.674–0.718) | 0.647 | 0.478 | 0.177 | 0.193 | val |
| fu_asr_text_lr | 100.0% | 0.654 (0.626–0.688) | 0.610 | 0.431 | 0.179 | 0.205 | val |
| fu_audio_asr_lgbm | 100.0% | 0.723 (0.692–0.751) | 0.665 | 0.500 | 0.175 | 0.175 | val |
| fu_audio_asr_lr | 100.0% | 0.713 (0.677–0.744) | 0.665 | 0.499 | 0.171 | 0.196 | val |
| fu_audio_asrp_lgbm | 100.0% | 0.742 (0.715–0.767) | 0.680 | 0.515 | 0.163 | 0.175 | val |
| fu_audio_asrp_lr | 100.0% | 0.725 (0.700–0.749) | 0.673 | 0.509 | 0.169 | 0.179 | val |
| fu_audio_asrp_st_lgbm | 100.0% | 0.751 (0.725–0.777) | 0.686 | 0.522 | 0.160 | 0.191 | val |
| fu_audio_asrp_st_lr | 100.0% | 0.732 (0.704–0.761) | 0.673 | 0.509 | 0.167 | 0.184 | val |
| fu_audio_asrp_st_meta_lr | 100.0% | 0.736 (0.709–0.765) | 0.678 | 0.514 | 0.166 | 0.178 | val |
| fu_audio_asr_st_lr | 100.0% | 0.725 (0.692–0.758) | 0.666 | 0.501 | 0.168 | 0.187 | val |
| fu_audio_lgbm | 100.0% | 0.720 (0.686–0.752) | 0.663 | 0.498 | 0.181 | 0.186 | val |
| fu_audio_lr | 100.0% | 0.707 (0.669–0.741) | 0.662 | 0.496 | 0.173 | 0.190 | val |
| fu_audio_manual_lgbm | 100.0% | 0.775 (0.743–0.808) | 0.694 | 0.530 | 0.157 | 0.167 | val |
| fu_audio_manual_lgbm-asrtest | 100.0% | 0.693 (0.663–0.727) | 0.645 | 0.476 | 0.173 | 0.194 | val |
| fu_audio_manual_lr | 100.0% | 0.768 (0.733–0.804) | 0.699 | 0.538 | 0.157 | 0.185 | val |
| fu_audio_manual_lr-asrtest | 100.0% | 0.692 (0.661–0.724) | 0.646 | 0.477 | 0.172 | 0.211 | val |
| fu_audio_manualw_lr | 100.0% | 0.753 (0.714–0.792) | 0.692 | 0.532 | 0.157 | 0.172 | val |
| fu_audio_manualw_lr-asrtest | 100.0% | 0.753 (0.714–0.792) | 0.692 | 0.532 | 0.157 | 0.172 | val |
| fu_audio_mfull_lgbm | 100.0% | 0.775 (0.743–0.808) | 0.694 | 0.530 | 0.157 | 0.167 | val |
| fu_audio_mfull_lgbm-asrtest | 100.0% | 0.693 (0.663–0.727) | 0.645 | 0.476 | 0.173 | 0.194 | val |
| fu_audio_mfull_lr | 100.0% | 0.768 (0.733–0.804) | 0.699 | 0.538 | 0.157 | 0.185 | val |
| fu_audio_mfull_lr-asrtest | 100.0% | 0.692 (0.661–0.724) | 0.646 | 0.477 | 0.172 | 0.211 | val |
| fu_audio_st_lgbm | 100.0% | 0.740 (0.711–0.771) | 0.680 | 0.516 | 0.164 | 0.196 | val |
| fu_audio_st_lr | 100.0% | 0.721 (0.687–0.755) | 0.669 | 0.504 | 0.169 | 0.189 | val |
| fu_late_asrp_ft | 100.0% | 0.793 (0.766–0.825) | 0.721 | 0.560 | 0.154 | 0.303 | val |
| fu_late_audio_asr | 100.0% | 0.724 (0.691–0.755) | 0.670 | 0.506 | 0.168 | 0.321 | val |
| fu_late_audio_asrp | 100.0% | 0.734 (0.705–0.760) | 0.676 | 0.511 | 0.166 | 0.265 | val |
| fu_late_audio_asrp_ft | 100.0% | 0.796 (0.768–0.829) | 0.724 | 0.563 | 0.153 | 0.288 | val |
| fu_late_audio_asrp_st | 100.0% | 0.742 (0.714–0.772) | 0.679 | 0.516 | 0.165 | 0.315 | val |
| fu_late_audio_asrp_st_ft | 100.0% | 0.795 (0.767–0.828) | 0.722 | 0.561 | 0.153 | 0.289 | val |
| fu_late_audio_ft | 100.0% | 0.796 (0.767–0.829) | 0.721 | 0.559 | 0.153 | 0.279 | val |
| fu_late_audio_st | 100.0% | 0.729 (0.695–0.764) | 0.665 | 0.499 | 0.168 | 0.296 | val |
| fu_manual_text_lr | 100.0% | 0.764 (0.730–0.801) | 0.696 | 0.536 | 0.164 | 0.219 | val |
| fu_manual_text_lr-asrtest | 100.0% | 0.649 (0.620–0.685) | 0.609 | 0.426 | 0.179 | 0.237 | val |
| fu_manualw_text_lr | 100.0% | 0.740 (0.707–0.778) | 0.683 | 0.520 | 0.158 | 0.184 | val |
| fu_mfull_text_lr | 100.0% | 0.764 (0.730–0.801) | 0.696 | 0.536 | 0.164 | 0.219 | val |
| fu_mfull_text_lr-asrtest | 100.0% | 0.649 (0.620–0.685) | 0.609 | 0.426 | 0.179 | 0.237 | val |
| lgbm | 100.0% | 0.720 (0.686–0.752) | 0.663 | 0.498 | 0.181 | 0.186 | val |
| lgbm_text | 100.0% | 0.765 (0.733–0.800) | 0.695 | 0.532 | 0.163 | 0.175 | val |
| lr | 100.0% | 0.707 (0.669–0.741) | 0.662 | 0.496 | 0.173 | 0.190 | val |
| lr_text | 100.0% | 0.756 (0.720–0.792) | 0.695 | 0.533 | 0.161 | 0.196 | val |
| rf | 100.0% | 0.731 (0.698–0.761) | 0.676 | 0.513 | 0.166 | 0.215 | val |
| smartturn_ft_amionly_s0 | 100.0% | 0.803 (0.775–0.836) | 0.734 | 0.581 | 0.172 | 0.417 | val |
| smartturn_ft_amionly_s1 | 100.0% | 0.797 (0.770–0.829) | 0.730 | 0.568 | 0.232 | 0.528 | val |
| smartturn_ft_frozen_s0 | 100.0% | 0.781 (0.757–0.811) | 0.713 | 0.552 | 0.160 | 0.263 | val |
| smartturn_ft_main_s0 | 100.0% | 0.791 (0.764–0.826) | 0.718 | 0.557 | 0.159 | 0.252 | val |
| smartturn_ft_main_s1 | 100.0% | 0.772 (0.743–0.806) | 0.704 | 0.540 | 0.172 | 0.095 | val |
| smartturn_ft_n1000_s0 | 100.0% | 0.764 (0.732–0.798) | 0.702 | 0.539 | 0.180 | 0.197 | val |
| smartturn_ft_n1000_s1 | 100.0% | 0.771 (0.741–0.804) | 0.701 | 0.537 | 0.164 | 0.085 | val |
| smartturn_ft_n2000_s0 | 100.0% | 0.782 (0.752–0.815) | 0.711 | 0.547 | 0.165 | 0.139 | val |
| smartturn_ft_n2000_s1 | 100.0% | 0.788 (0.759–0.819) | 0.721 | 0.565 | 0.180 | 0.209 | val |
| smartturn_ft_n500_s0 | 100.0% | 0.755 (0.728–0.784) | 0.701 | 0.536 | 0.201 | 0.040 | val |
| smartturn_ft_n500_s1 | 100.0% | 0.746 (0.725–0.775) | 0.687 | 0.523 | 0.230 | 0.135 | val |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 100.0% | 0.773 (0.738–0.811) | 0.706 | 0.547 | 0.191 | 0.373 | val |
| smartturn_ft_whisper_amionly_s0 | 100.0% | 0.785 (0.753–0.820) | 0.713 | 0.549 | 0.181 | 0.266 | val |
| smartturn_ft_whisper_amionly_s1 | 100.0% | 0.799 (0.767–0.835) | 0.726 | 0.563 | 0.213 | 0.464 | val |
| smartturn_v3 | 100.0% | 0.623 (0.598–0.652) | 0.599 | 0.441 | 0.292 | 0.051 | val |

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
| fu_asrp_text_meta_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asr_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asr_lr | 700 | 0.864 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asr_st_lr | 700 | 0.916 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_lgbm | 700 | 0.684 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_st_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_st_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_st_meta_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_lr | 700 | 0.860 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manual_lgbm | 700 | 0.589 | same interruptions as 700 ms | 699 (698–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manual_lgbm-asrtest | 700 | 0.584 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manual_lr | 700 | 0.744 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manual_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manualw_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manualw_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_mfull_lgbm | 700 | 0.589 | same interruptions as 700 ms | 699 (698–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_mfull_lgbm-asrtest | 700 | 0.584 | same interruptions as 700 ms | 699 (697–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_mfull_lr | 700 | 0.744 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_mfull_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_st_lgbm | 700 | 0.721 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_st_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_asrp_ft | 700 | 0.876 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asr | 700 | 0.843 | same interruptions as 700 ms | 699 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp | 700 | 0.962 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_ft | 700 | 0.872 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_st | 700 | 0.954 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_st_ft | 700 | 0.874 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_ft | 700 | 0.863 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_st | 700 | 0.847 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_manual_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_manual_text_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_manualw_text_lr | 700 | 0.848 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_mfull_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_mfull_text_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lgbm_text | 700 | 0.598 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lr | 700 | 0.860 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lr_text | 700 | 0.797 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| rf | 700 | 0.655 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_amionly_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_amionly_s1 | 700 | 0.971 | same interruptions as 700 ms | 699 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_frozen_s0 | 700 | 0.981 | same interruptions as 700 ms | 699 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s0 | 700 | 0.957 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n1000_s0 | 700 | 0.988 | same interruptions as 700 ms | 699 (698–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n1000_s1 | 700 | 0.966 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n2000_s0 | 700 | 0.975 | same interruptions as 700 ms | 699 (698–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n2000_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n500_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n500_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 700 | 0.905 | same interruptions as 700 ms | 680 (670–688) | 700 | 28.9% (25.9%–32.3%) | 0.3% | 697 |
| smartturn_ft_whisper_amionly_s0 | 700 | 0.893 | same interruptions as 700 ms | 698 (696–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_s1 | 700 | 0.880 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_v3 | 700 | 0.988 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.2%) | 0.1% | 699 |
| fu_asr_text_lr | 1500 | 0.217 | same interruptions as 700 ms | 862 (812–909) | 1500 | 31.1% (26.0%–35.5%) | 26.7% | 663 |
| fu_asrp_text_lr | 1500 | 0.228 | same interruptions as 700 ms | 811 (765–852) | 200 | 31.6% (26.6%–35.5%) | 27.7% | 656 |
| fu_asrp_text_meta_lr | 1500 | 0.203 | same interruptions as 700 ms | 753 (705–803) | 200 | 31.7% (27.1%–35.8%) | 27.7% | 654 |
| fu_audio_asr_lgbm | 1500 | 0.203 | same interruptions as 700 ms | 728 (668–787) | 200 | 31.2% (28.1%–34.0%) | 27.0% | 662 |
| fu_audio_asr_lr | 1500 | 0.203 | same interruptions as 700 ms | 744 (683–811) | 200 | 30.4% (26.5%–33.8%) | 26.3% | 673 |
| fu_audio_asr_st_lr | 1500 | 0.205 | same interruptions as 700 ms | 685 (610–773) | 200 | 32.8% (28.5%–36.1%) | 28.8% | 638 |
| fu_audio_asrp_lgbm | 1500 | 0.215 | same interruptions as 700 ms | 661 (606–711) | 200 | 31.6% (28.0%–35.1%) | 27.6% | 656 |
| fu_audio_asrp_lr | 1500 | 0.211 | same interruptions as 700 ms | 709 (658–762) | 200 | 31.0% (26.7%–34.6%) | 27.0% | 665 |
| fu_audio_asrp_st_lgbm | 1500 | 0.215 | same interruptions as 700 ms | 630 (584–681) | 200 | 32.9% (29.2%–35.8%) | 29.2% | 637 |
| fu_audio_asrp_st_lr | 1500 | 0.210 | same interruptions as 700 ms | 674 (618–743) | 200 | 32.3% (28.3%–35.5%) | 28.4% | 645 |
| fu_audio_asrp_st_meta_lr | 1500 | 0.196 | same interruptions as 700 ms | 662 (598–733) | 200 | 32.7% (28.7%–36.1%) | 29.1% | 639 |
| fu_audio_lgbm | 1500 | 0.195 | same interruptions as 700 ms | 707 (650–769) | 200 | 32.4% (29.0%–35.4%) | 28.4% | 644 |
| fu_audio_lr | 1500 | 0.210 | same interruptions as 700 ms | 750 (685–814) | 200 | 30.1% (25.9%–33.9%) | 25.7% | 678 |
| fu_audio_manual_lgbm | 1500 | 0.192 | same interruptions as 700 ms | 604 (555–645) | 200 | 31.3% (27.4%–34.9%) | 27.3% | 661 |
| fu_audio_manual_lgbm-asrtest | 1500 | 0.205 | same interruptions as 700 ms | 778 (724–834) | 200 | 30.7% (27.0%–33.9%) | 26.8% | 669 |
| fu_audio_manual_lr | 1500 | 0.218 | same interruptions as 700 ms | 626 (561–688) | 200 | 30.5% (26.7%–34.1%) | 26.3% | 672 |
| fu_audio_manual_lr-asrtest | 1500 | 0.232 | same interruptions as 700 ms | 793 (728–859) | 200 | 30.1% (25.9%–33.4%) | 25.7% | 679 |
| fu_audio_manualw_lr | 1500 | 0.183 | same interruptions as 700 ms | 663 (600–732) | 200 | 29.8% (26.3%–32.4%) | 25.6% | 683 |
| fu_audio_manualw_lr-asrtest | 1500 | 0.183 | same interruptions as 700 ms | 663 (600–732) | 200 | 29.8% (26.3%–32.4%) | 25.6% | 683 |
| fu_audio_mfull_lgbm | 1500 | 0.192 | same interruptions as 700 ms | 604 (555–645) | 200 | 31.3% (27.4%–34.9%) | 27.3% | 661 |
| fu_audio_mfull_lgbm-asrtest | 1500 | 0.205 | same interruptions as 700 ms | 778 (724–834) | 200 | 30.7% (27.0%–33.9%) | 26.8% | 669 |
| fu_audio_mfull_lr | 1500 | 0.218 | same interruptions as 700 ms | 626 (561–688) | 200 | 30.5% (26.7%–34.1%) | 26.3% | 672 |
| fu_audio_mfull_lr-asrtest | 1500 | 0.232 | same interruptions as 700 ms | 793 (728–859) | 200 | 30.1% (25.9%–33.4%) | 25.7% | 679 |
| fu_audio_st_lgbm | 1500 | 0.212 | same interruptions as 700 ms | 646 (595–703) | 200 | 33.1% (28.6%–36.8%) | 29.4% | 633 |
| fu_audio_st_lr | 1500 | 0.210 | same interruptions as 700 ms | 689 (619–768) | 200 | 32.9% (28.3%–36.7%) | 28.9% | 636 |
| fu_late_asrp_ft | 1500 | 0.324 | same interruptions as 700 ms | 522 (451–585) | 200 | 34.7% (28.8%–40.9%) | 31.2% | 609 |
| fu_late_audio_asr | 1500 | 0.320 | same interruptions as 700 ms | 698 (639–760) | 200 | 31.9% (28.6%–35.0%) | 27.7% | 651 |
| fu_late_audio_asrp | 1500 | 0.326 | same interruptions as 700 ms | 687 (631–749) | 200 | 31.5% (28.1%–34.5%) | 27.5% | 657 |
| fu_late_audio_asrp_ft | 1500 | 0.316 | same interruptions as 700 ms | 514 (443–582) | 200 | 34.1% (28.4%–40.0%) | 30.6% | 619 |
| fu_late_audio_asrp_st | 1500 | 0.326 | same interruptions as 700 ms | 655 (599–721) | 200 | 33.1% (29.3%–35.9%) | 29.4% | 633 |
| fu_late_audio_asrp_st_ft | 1500 | 0.316 | same interruptions as 700 ms | 514 (441–580) | 200 | 34.3% (28.6%–40.1%) | 30.7% | 616 |
| fu_late_audio_ft | 1500 | 0.323 | same interruptions as 700 ms | 524 (448–592) | 200 | 33.8% (27.8%–40.0%) | 30.1% | 624 |
| fu_late_audio_st | 1500 | 0.323 | same interruptions as 700 ms | 678 (615–757) | 200 | 33.8% (29.7%–37.1%) | 30.1% | 623 |
| fu_manual_text_lr | 1500 | 0.230 | same interruptions as 700 ms | 652 (599–696) | 200 | 30.5% (26.8%–33.8%) | 26.3% | 673 |
| fu_manual_text_lr-asrtest | 1500 | 0.237 | same interruptions as 700 ms | 866 (811–920) | 1500 | 31.3% (26.1%–35.7%) | 26.9% | 660 |
| fu_manualw_text_lr | 1500 | 0.193 | same interruptions as 700 ms | 675 (619–731) | 200 | 30.6% (26.9%–33.5%) | 26.4% | 671 |
| fu_mfull_text_lr | 1500 | 0.230 | same interruptions as 700 ms | 652 (599–696) | 200 | 30.5% (26.8%–33.8%) | 26.3% | 673 |
| fu_mfull_text_lr-asrtest | 1500 | 0.237 | same interruptions as 700 ms | 866 (811–920) | 1500 | 31.3% (26.1%–35.7%) | 26.9% | 660 |
| lgbm | 1500 | 0.195 | same interruptions as 700 ms | 707 (650–769) | 200 | 32.4% (29.0%–35.4%) | 28.4% | 644 |
| lgbm_text | 1500 | 0.199 | same interruptions as 700 ms | 636 (583–679) | 200 | 30.7% (27.0%–34.3%) | 26.6% | 669 |
| lr | 1500 | 0.210 | same interruptions as 700 ms | 750 (685–814) | 200 | 30.1% (25.9%–33.9%) | 25.7% | 678 |
| lr_text | 1500 | 0.235 | same interruptions as 700 ms | 654 (590–722) | 200 | 30.3% (26.3%–34.0%) | 26.0% | 676 |
| rf | 1500 | 0.232 | same interruptions as 700 ms | 699 (642–744) | 200 | 31.0% (27.0%–35.7%) | 26.8% | 664 |
| smartturn_ft_amionly_s0 | 1500 | 0.372 | same interruptions as 700 ms | 509 (431–589) | 200 | 33.0% (25.8%–40.2%) | 29.3% | 636 |
| smartturn_ft_amionly_s1 | 1500 | 0.608 | same interruptions as 700 ms | 522 (451–584) | 200 | 32.8% (26.0%–39.3%) | 29.1% | 638 |
| smartturn_ft_frozen_s0 | 1500 | 0.281 | same interruptions as 700 ms | 551 (481–619) | 200 | 34.2% (28.9%–39.2%) | 30.8% | 616 |
| smartturn_ft_main_s0 | 1500 | 0.281 | same interruptions as 700 ms | 512 (436–580) | 200 | 35.2% (29.1%–41.9%) | 31.7% | 602 |
| smartturn_ft_main_s1 | 1500 | 0.139 | same interruptions as 700 ms | 537 (448–632) | 200 | 35.6% (28.7%–43.0%) | 32.3% | 597 |
| smartturn_ft_n1000_s0 | 1500 | 0.255 | same interruptions as 700 ms | 569 (476–657) | 200 | 35.0% (28.4%–44.0%) | 31.5% | 605 |
| smartturn_ft_n1000_s1 | 1500 | 0.132 | same interruptions as 700 ms | 579 (510–641) | 200 | 33.5% (28.9%–38.8%) | 29.9% | 627 |
| smartturn_ft_n2000_s0 | 1500 | 0.203 | same interruptions as 700 ms | 517 (426–599) | 200 | 35.3% (28.4%–44.0%) | 32.0% | 601 |
| smartturn_ft_n2000_s1 | 1500 | 0.138 | same interruptions as 700 ms | 504 (437–566) | 200 | 35.2% (29.2%–41.8%) | 31.8% | 603 |
| smartturn_ft_n500_s0 | 1500 | 0.102 | same interruptions as 700 ms | 599 (527–663) | 200 | 34.3% (29.4%–40.3%) | 30.8% | 615 |
| smartturn_ft_n500_s1 | 1500 | 0.230 | same interruptions as 700 ms | 631 (576–692) | 200 | 33.4% (29.4%–36.7%) | 29.9% | 629 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 1500 | 0.399 | same interruptions as 700 ms | 617 (538–694) | 200 | 31.2% (25.5%–38.6%) | 26.9% | 661 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.314 | same interruptions as 700 ms | 550 (467–629) | 200 | 32.9% (25.5%–41.5%) | 29.0% | 636 |
| smartturn_ft_whisper_amionly_s1 | 1500 | 0.523 | same interruptions as 700 ms | 472 (391–545) | 200 | 36.3% (27.9%–46.8%) | 32.9% | 588 |
| smartturn_v3 | 1500 | 0.480 | same interruptions as 700 ms | 941 (853–1035) | 1500 | 34.4% (29.1%–38.5%) | 30.4% | 614 |
| fu_asr_text_lr | 1500 | 0.184 | same latency as 700 ms | 724 (671–772) | 200 | 41.4% (35.0%–46.5%) | 38.2% | 528 |
| fu_asrp_text_lr | 1500 | 0.187 | same latency as 700 ms | 670 (627–707) | 200 | 41.5% (35.8%–45.9%) | 38.7% | 527 |
| fu_asrp_text_meta_lr | 1500 | 0.189 | same latency as 700 ms | 680 (634–725) | 200 | 37.8% (32.6%–42.0%) | 34.4% | 570 |
| fu_audio_asr_lgbm | 1500 | 0.192 | same latency as 700 ms | 672 (606–734) | 200 | 34.5% (31.3%–37.7%) | 30.7% | 613 |
| fu_audio_asr_lr | 1500 | 0.194 | same latency as 700 ms | 702 (642–767) | 200 | 32.5% (28.6%–35.9%) | 28.6% | 642 |
| fu_audio_asr_st_lr | 1500 | 0.205 | same latency as 700 ms | 685 (610–773) | 200 | 32.8% (28.5%–36.1%) | 28.8% | 638 |
| fu_audio_asrp_lgbm | 1500 | 0.211 | same latency as 700 ms | 649 (596–700) | 200 | 32.2% (28.5%–35.9%) | 28.3% | 647 |
| fu_audio_asrp_lr | 1500 | 0.199 | same latency as 700 ms | 668 (621–718) | 200 | 33.1% (28.6%–36.7%) | 29.3% | 634 |
| fu_audio_asrp_st_lgbm | 1500 | 0.221 | same latency as 700 ms | 641 (594–693) | 200 | 31.8% (28.2%–34.7%) | 27.9% | 653 |
| fu_audio_asrp_st_lr | 1500 | 0.210 | same latency as 700 ms | 674 (618–743) | 200 | 32.3% (28.3%–35.5%) | 28.4% | 645 |
| fu_audio_asrp_st_meta_lr | 1500 | 0.204 | same latency as 700 ms | 687 (620–757) | 200 | 31.1% (27.2%–34.4%) | 27.2% | 664 |
| fu_audio_lgbm | 1500 | 0.190 | same latency as 700 ms | 643 (590–706) | 200 | 36.7% (32.9%–40.2%) | 33.1% | 583 |
| fu_audio_lr | 1500 | 0.196 | same latency as 700 ms | 696 (634–758) | 200 | 33.3% (28.6%–37.3%) | 29.4% | 631 |
| fu_audio_manual_lgbm | 1500 | 0.204 | same latency as 700 ms | 646 (587–697) | 200 | 28.5% (25.1%–31.9%) | 24.2% | 703 |
| fu_audio_manual_lgbm-asrtest | 1500 | 0.190 | same latency as 700 ms | 670 (623–712) | 200 | 38.5% (33.6%–42.2%) | 35.3% | 561 |
| fu_audio_manual_lr | 1500 | 0.233 | same latency as 700 ms | 662 (596–726) | 200 | 28.2% (24.6%–31.6%) | 23.7% | 708 |
| fu_audio_manual_lr-asrtest | 1500 | 0.212 | same latency as 700 ms | 712 (652–773) | 200 | 35.1% (30.7%–38.4%) | 31.3% | 604 |
| fu_audio_manualw_lr | 1500 | 0.188 | same latency as 700 ms | 676 (611–747) | 200 | 29.0% (25.5%–31.6%) | 24.7% | 695 |
| fu_audio_manualw_lr-asrtest | 1500 | 0.188 | same latency as 700 ms | 676 (611–747) | 200 | 29.0% (25.5%–31.6%) | 24.7% | 695 |
| fu_audio_mfull_lgbm | 1500 | 0.204 | same latency as 700 ms | 646 (587–697) | 200 | 28.5% (25.1%–31.9%) | 24.2% | 703 |
| fu_audio_mfull_lgbm-asrtest | 1500 | 0.190 | same latency as 700 ms | 670 (623–712) | 200 | 38.5% (33.6%–42.2%) | 35.3% | 561 |
| fu_audio_mfull_lr | 1500 | 0.233 | same latency as 700 ms | 662 (596–726) | 200 | 28.2% (24.6%–31.6%) | 23.7% | 708 |
| fu_audio_mfull_lr-asrtest | 1500 | 0.212 | same latency as 700 ms | 712 (652–773) | 200 | 35.1% (30.7%–38.4%) | 31.3% | 604 |
| fu_audio_st_lgbm | 1500 | 0.212 | same latency as 700 ms | 646 (595–703) | 200 | 33.1% (28.6%–36.8%) | 29.4% | 633 |
| fu_audio_st_lr | 1500 | 0.212 | same latency as 700 ms | 700 (627–780) | 200 | 32.5% (28.0%–36.3%) | 28.5% | 642 |
| fu_late_asrp_ft | 1500 | 0.395 | same latency as 700 ms | 612 (524–689) | 200 | 28.6% (23.4%–34.0%) | 24.4% | 701 |
| fu_late_audio_asr | 1500 | 0.308 | same latency as 700 ms | 671 (613–734) | 200 | 34.0% (30.6%–37.1%) | 30.1% | 620 |
| fu_late_audio_asrp | 1500 | 0.312 | same latency as 700 ms | 652 (598–711) | 200 | 33.4% (29.6%–36.4%) | 29.6% | 629 |
| fu_late_audio_asrp_ft | 1500 | 0.384 | same latency as 700 ms | 614 (533–688) | 200 | 28.4% (23.7%–33.3%) | 24.2% | 705 |
| fu_late_audio_asrp_st | 1500 | 0.328 | same latency as 700 ms | 663 (607–730) | 200 | 32.7% (29.0%–35.5%) | 28.9% | 639 |
| fu_late_audio_asrp_st_ft | 1500 | 0.384 | same latency as 700 ms | 615 (532–691) | 200 | 28.4% (23.7%–33.4%) | 24.2% | 704 |
| fu_late_audio_ft | 1500 | 0.387 | same latency as 700 ms | 608 (519–686) | 200 | 28.5% (23.6%–33.8%) | 24.3% | 703 |
| fu_late_audio_st | 1500 | 0.319 | same latency as 700 ms | 668 (605–746) | 200 | 34.5% (30.4%–37.9%) | 31.0% | 612 |
| fu_manual_text_lr | 1500 | 0.234 | same latency as 700 ms | 667 (612–712) | 200 | 29.4% (25.8%–32.7%) | 25.1% | 688 |
| fu_manual_text_lr-asrtest | 1500 | 0.212 | same latency as 700 ms | 707 (648–759) | 200 | 44.1% (37.2%–49.7%) | 41.1% | 499 |
| fu_manualw_text_lr | 1500 | 0.187 | same latency as 700 ms | 662 (605–719) | 200 | 31.8% (28.0%–34.8%) | 27.8% | 653 |
| fu_mfull_text_lr | 1500 | 0.234 | same latency as 700 ms | 667 (612–712) | 200 | 29.4% (25.8%–32.7%) | 25.1% | 688 |
| fu_mfull_text_lr-asrtest | 1500 | 0.212 | same latency as 700 ms | 707 (648–759) | 200 | 44.1% (37.2%–49.7%) | 41.1% | 499 |
| lgbm | 1500 | 0.190 | same latency as 700 ms | 643 (590–706) | 200 | 36.7% (32.9%–40.2%) | 33.1% | 583 |
| lgbm_text | 1500 | 0.199 | same latency as 700 ms | 636 (583–679) | 200 | 30.7% (27.0%–34.3%) | 26.6% | 669 |
| lr | 1500 | 0.196 | same latency as 700 ms | 696 (634–758) | 200 | 33.3% (28.6%–37.3%) | 29.4% | 631 |
| lr_text | 1500 | 0.246 | same latency as 700 ms | 679 (614–748) | 200 | 28.9% (25.1%–32.4%) | 24.4% | 697 |
| rf | 1500 | 0.214 | same latency as 700 ms | 632 (583–673) | 200 | 35.2% (30.5%–40.3%) | 31.7% | 602 |
| smartturn_ft_amionly_s0 | 1500 | 0.533 | same latency as 700 ms | 639 (539–730) | 200 | 25.7% (20.1%–31.7%) | 21.1% | 754 |
| smartturn_ft_amionly_s1 | 1500 | 0.711 | same latency as 700 ms | 611 (544–670) | 200 | 27.5% (22.3%–32.6%) | 23.2% | 721 |
| smartturn_ft_frozen_s0 | 1500 | 0.348 | same latency as 700 ms | 630 (550–705) | 200 | 29.4% (25.0%–33.4%) | 25.2% | 690 |
| smartturn_ft_main_s0 | 1500 | 0.389 | same latency as 700 ms | 609 (517–690) | 200 | 29.0% (23.7%–34.7%) | 24.7% | 695 |
| smartturn_ft_main_s1 | 1500 | 0.187 | same latency as 700 ms | 590 (498–685) | 200 | 32.1% (25.7%–39.0%) | 28.4% | 648 |
| smartturn_ft_n1000_s0 | 1500 | 0.330 | same latency as 700 ms | 651 (556–739) | 200 | 30.4% (24.5%–38.6%) | 26.3% | 673 |
| smartturn_ft_n1000_s1 | 1500 | 0.173 | same latency as 700 ms | 644 (567–711) | 200 | 29.9% (25.8%–34.7%) | 25.8% | 682 |
| smartturn_ft_n2000_s0 | 1500 | 0.282 | same latency as 700 ms | 593 (501–682) | 200 | 30.9% (24.6%–39.3%) | 27.0% | 666 |
| smartturn_ft_n2000_s1 | 1500 | 0.264 | same latency as 700 ms | 617 (534–690) | 200 | 29.2% (24.0%–34.9%) | 25.0% | 692 |
| smartturn_ft_n500_s0 | 1500 | 0.088 | same latency as 700 ms | 574 (504–636) | 200 | 35.6% (30.5%–41.9%) | 32.2% | 597 |
| smartturn_ft_n500_s1 | 1500 | 0.191 | same latency as 700 ms | 612 (559–668) | 200 | 34.6% (30.2%–38.1%) | 31.3% | 612 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 1500 | 0.429 | same latency as 700 ms | 660 (572–747) | 200 | 29.0% (23.8%–35.6%) | 24.4% | 694 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.395 | same latency as 700 ms | 643 (553–723) | 200 | 27.9% (21.7%–34.9%) | 23.4% | 714 |
| smartturn_ft_whisper_amionly_s1 | 1500 | 0.639 | same latency as 700 ms | 557 (463–635) | 200 | 30.8% (23.4%–40.6%) | 26.8% | 667 |
| smartturn_v3 | 1500 | 0.140 | same latency as 700 ms | 715 (631–805) | 200 | 45.4% (39.5%–50.1%) | 42.9% | 488 |

![latency vs interruptions](eval_ami_headset.png)
