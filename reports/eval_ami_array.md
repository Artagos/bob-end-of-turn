# Evaluation: `data/manifests/ami_array.parquet`, split `test`

10175 examples, 25.1% shifts. Holds with known pause_ms: 7617/7617 (0 excluded from interruption rates).

Dropped 1513 examples whose clip contains the next speaker (`--drop-leak`). Brackets: 95% bootstrap interval, 1000 resamples of whole speakers; test has 16 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| fu_asrp_text_lr | 100.0% | 0.628 (0.601–0.664) | 0.586 | 0.406 | 0.185 | 0.210 | val |
| fu_asrp_text_meta_lr | 100.0% | 0.640 (0.609–0.682) | 0.592 | 0.409 | 0.184 | 0.208 | val |
| fu_asr_text_lr | 100.0% | 0.593 (0.566–0.630) | 0.566 | 0.373 | 0.189 | 0.196 | val |
| fu_audio_asr_lgbm | 100.0% | 0.631 (0.607–0.663) | 0.597 | 0.429 | 0.185 | 0.175 | val |
| fu_audio_asr_lr | 100.0% | 0.634 (0.605–0.671) | 0.594 | 0.416 | 0.185 | 0.194 | val |
| fu_audio_asrp_lgbm | 100.0% | 0.655 (0.631–0.687) | 0.612 | 0.441 | 0.182 | 0.186 | val |
| fu_audio_asrp_lr | 100.0% | 0.656 (0.633–0.690) | 0.613 | 0.444 | 0.182 | 0.193 | val |
| fu_audio_asrp_st_lgbm | 100.0% | 0.669 (0.648–0.700) | 0.623 | 0.452 | 0.180 | 0.190 | val |
| fu_audio_asrp_st_lr | 100.0% | 0.662 (0.641–0.692) | 0.606 | 0.426 | 0.182 | 0.218 | val |
| fu_audio_asrp_st_meta_lr | 100.0% | 0.672 (0.649–0.703) | 0.622 | 0.449 | 0.181 | 0.199 | val |
| fu_audio_asr_st_lr | 100.0% | 0.643 (0.620–0.672) | 0.595 | 0.434 | 0.184 | 0.156 | val |
| fu_audio_lgbm | 100.0% | 0.619 (0.600–0.644) | 0.585 | 0.425 | 0.186 | 0.175 | val |
| fu_audio_lr | 100.0% | 0.609 (0.580–0.644) | 0.577 | 0.400 | 0.187 | 0.197 | val |
| fu_audio_manual_lgbm | 100.0% | 0.763 (0.729–0.798) | 0.702 | 0.541 | 0.177 | 0.187 | val |
| fu_audio_manual_lgbm-asrtest | 100.0% | 0.596 (0.570–0.634) | 0.573 | 0.404 | 0.189 | 0.187 | val |
| fu_audio_manual_lr | 100.0% | 0.771 (0.736–0.807) | 0.701 | 0.541 | 0.156 | 0.208 | val |
| fu_audio_manual_lr-asrtest | 100.0% | 0.598 (0.569–0.640) | 0.571 | 0.381 | 0.186 | 0.231 | val |
| fu_audio_manualw_lr | 100.0% | 0.754 (0.720–0.792) | 0.693 | 0.530 | 0.157 | 0.158 | val |
| fu_audio_manualw_lr-asrtest | 100.0% | 0.754 (0.720–0.792) | 0.693 | 0.530 | 0.157 | 0.158 | val |
| fu_audio_mfull_lgbm | 100.0% | 0.763 (0.729–0.798) | 0.702 | 0.541 | 0.177 | 0.187 | val |
| fu_audio_mfull_lgbm-asrtest | 100.0% | 0.596 (0.570–0.634) | 0.573 | 0.404 | 0.189 | 0.187 | val |
| fu_audio_mfull_lr | 100.0% | 0.771 (0.736–0.807) | 0.701 | 0.541 | 0.156 | 0.208 | val |
| fu_audio_mfull_lr-asrtest | 100.0% | 0.598 (0.569–0.640) | 0.571 | 0.381 | 0.186 | 0.231 | val |
| fu_audio_st_lgbm | 100.0% | 0.641 (0.623–0.666) | 0.601 | 0.438 | 0.184 | 0.179 | val |
| fu_audio_st_lr | 100.0% | 0.625 (0.600–0.654) | 0.586 | 0.419 | 0.185 | 0.186 | val |
| fu_late_asrp_ft | 100.0% | 0.741 (0.713–0.777) | 0.686 | 0.521 | 0.169 | 0.284 | val |
| fu_late_audio_asr | 100.0% | 0.629 (0.605–0.664) | 0.592 | 0.412 | 0.184 | 0.325 | val |
| fu_late_audio_asrp | 100.0% | 0.654 (0.629–0.690) | 0.614 | 0.448 | 0.182 | 0.293 | val |
| fu_late_audio_asrp_ft | 100.0% | 0.741 (0.713–0.777) | 0.687 | 0.521 | 0.169 | 0.290 | val |
| fu_late_audio_asrp_st | 100.0% | 0.662 (0.641–0.692) | 0.618 | 0.453 | 0.181 | 0.290 | val |
| fu_late_audio_asrp_st_ft | 100.0% | 0.741 (0.713–0.777) | 0.687 | 0.522 | 0.169 | 0.284 | val |
| fu_late_audio_ft | 100.0% | 0.740 (0.711–0.776) | 0.682 | 0.517 | 0.169 | 0.301 | val |
| fu_late_audio_st | 100.0% | 0.632 (0.614–0.655) | 0.599 | 0.443 | 0.184 | 0.272 | val |
| fu_manual_text_lr | 100.0% | 0.764 (0.730–0.801) | 0.696 | 0.536 | 0.164 | 0.219 | val |
| fu_manual_text_lr-asrtest | 100.0% | 0.572 (0.544–0.613) | 0.555 | 0.352 | 0.188 | 0.232 | val |
| fu_manualw_text_lr | 100.0% | 0.740 (0.707–0.778) | 0.683 | 0.520 | 0.158 | 0.184 | val |
| fu_mfull_text_lr | 100.0% | 0.764 (0.730–0.801) | 0.696 | 0.536 | 0.164 | 0.219 | val |
| fu_mfull_text_lr-asrtest | 100.0% | 0.572 (0.544–0.613) | 0.555 | 0.352 | 0.188 | 0.232 | val |
| lgbm | 100.0% | 0.619 (0.600–0.644) | 0.585 | 0.425 | 0.186 | 0.175 | val |
| lgbm-ami_headset | 100.0% | 0.574 (0.551–0.604) | 0.544 | 0.399 | 0.186 | 0.199 | val |
| lgbm_text | 100.0% | 0.757 (0.726–0.794) | 0.693 | 0.529 | 0.158 | 0.169 | val |
| lgbm_text-ami_headset | 100.0% | 0.738 (0.705–0.775) | 0.686 | 0.524 | 0.165 | 0.245 | val |
| lr | 100.0% | 0.609 (0.580–0.644) | 0.577 | 0.400 | 0.187 | 0.197 | val |
| lr-ami_headset | 100.0% | 0.608 (0.582–0.638) | 0.582 | 0.406 | 0.186 | 0.257 | val |
| lr_text | 100.0% | 0.757 (0.724–0.793) | 0.698 | 0.537 | 0.161 | 0.232 | val |
| lr_text-ami_headset | 100.0% | 0.738 (0.706–0.773) | 0.686 | 0.523 | 0.164 | 0.253 | val |
| rf | 100.0% | 0.616 (0.597–0.641) | 0.584 | 0.426 | 0.185 | 0.185 | val |
| rf-ami_headset | 100.0% | 0.594 (0.571–0.623) | 0.560 | 0.406 | 0.192 | 0.267 | val |
| smartturn_ft_amionly_s0 | 100.0% | 0.740 (0.706–0.784) | 0.683 | 0.519 | 0.200 | 0.416 | val |
| smartturn_ft_amionly_s1 | 100.0% | 0.741 (0.707–0.782) | 0.684 | 0.519 | 0.244 | 0.469 | val |
| smartturn_ft_frozen_s0 | 100.0% | 0.732 (0.705–0.763) | 0.673 | 0.508 | 0.183 | 0.269 | val |
| smartturn_ft_main_s0 | 100.0% | 0.740 (0.711–0.776) | 0.684 | 0.520 | 0.174 | 0.293 | val |
| smartturn_ft_main_s1 | 100.0% | 0.719 (0.682–0.761) | 0.672 | 0.507 | 0.187 | 0.138 | val |
| smartturn_ft_n1000_s0 | 100.0% | 0.706 (0.672–0.745) | 0.661 | 0.495 | 0.214 | 0.422 | val |
| smartturn_ft_n1000_s1 | 100.0% | 0.696 (0.663–0.735) | 0.648 | 0.485 | 0.190 | 0.269 | val |
| smartturn_ft_n2000_s0 | 100.0% | 0.728 (0.692–0.764) | 0.677 | 0.511 | 0.178 | 0.128 | val |
| smartturn_ft_n2000_s1 | 100.0% | 0.733 (0.697–0.770) | 0.681 | 0.516 | 0.206 | 0.163 | val |
| smartturn_ft_n500_s0 | 100.0% | 0.709 (0.677–0.741) | 0.661 | 0.496 | 0.222 | 0.029 | val |
| smartturn_ft_n500_s1 | 100.0% | 0.696 (0.671–0.727) | 0.647 | 0.484 | 0.253 | 0.028 | val |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 100.0% | 0.673 (0.635–0.718) | 0.626 | 0.458 | 0.223 | 0.410 | val |
| smartturn_ft_whisper_amionly_s0 | 100.0% | 0.735 (0.701–0.775) | 0.684 | 0.519 | 0.210 | 0.338 | val |
| smartturn_ft_whisper_amionly_s1 | 100.0% | 0.740 (0.695–0.785) | 0.690 | 0.524 | 0.251 | 0.490 | val |
| smartturn_v3 | 100.0% | 0.590 (0.568–0.612) | 0.574 | 0.430 | 0.324 | 0.034 | val |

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
| fu_asrp_text_meta_lr | 700 | 0.898 | same interruptions as 700 ms | 699 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asr_lgbm | 700 | 0.533 | same interruptions as 700 ms | 699 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asr_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asr_st_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_lgbm | 700 | 0.538 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_lr | 700 | 0.895 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_st_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_st_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_asrp_st_meta_lr | 700 | 0.875 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_lgbm | 700 | 0.475 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manual_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manual_lgbm-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manual_lr | 700 | 0.676 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manual_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manualw_lr | 700 | 0.871 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_manualw_lr-asrtest | 700 | 0.871 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_mfull_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_mfull_lgbm-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_mfull_lr | 700 | 0.676 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_mfull_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_st_lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_audio_st_lr | 700 | 0.728 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_asrp_ft | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asr | 700 | 0.755 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp | 700 | 0.965 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_ft | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_st | 700 | 0.945 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_asrp_st_ft | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_ft | 700 | 0.837 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_late_audio_st | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_manual_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_manual_text_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_manualw_text_lr | 700 | 0.848 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_mfull_text_lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_mfull_text_lr-asrtest | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lgbm | 700 | 0.475 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lgbm-ami_headset | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lgbm_text | 700 | 0.663 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lgbm_text-ami_headset | 700 | 0.608 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lr-ami_headset | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lr_text | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lr_text-ami_headset | 700 | 0.801 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| rf | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| rf-ami_headset | 700 | 0.637 | same interruptions as 700 ms | 699 (698–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_amionly_s0 | 700 | 0.929 | same interruptions as 700 ms | 697 (695–699) | 700 | 28.8% (25.8%–32.2%) | 0.2% | 698 |
| smartturn_ft_amionly_s1 | 700 | 0.966 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_frozen_s0 | 700 | 0.973 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s0 | 700 | 0.959 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s1 | 700 | 0.983 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n1000_s0 | 700 | 0.985 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n1000_s1 | 700 | 0.955 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n2000_s0 | 700 | 0.960 | same interruptions as 700 ms | 699 (698–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n2000_s1 | 700 | 0.988 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n500_s0 | 700 | 0.990 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_n500_s1 | 700 | 0.992 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 700 | 0.905 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_s0 | 700 | 0.890 | same interruptions as 700 ms | 699 (698–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_s1 | 700 | 0.879 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_v3 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| fu_asr_text_lr | 1500 | 0.203 | same interruptions as 700 ms | 984 (919–1044) | 1500 | 31.2% (25.8%–35.8%) | 27.0% | 662 |
| fu_asrp_text_lr | 1500 | 0.228 | same interruptions as 700 ms | 948 (903–989) | 1500 | 30.8% (25.9%–34.9%) | 26.8% | 667 |
| fu_asrp_text_meta_lr | 1500 | 0.224 | same interruptions as 700 ms | 945 (889–997) | 1500 | 29.3% (23.3%–34.8%) | 25.2% | 691 |
| fu_audio_asr_lgbm | 1500 | 0.210 | same interruptions as 700 ms | 921 (866–968) | 1500 | 31.3% (26.3%–35.8%) | 27.1% | 660 |
| fu_audio_asr_lr | 1500 | 0.207 | same interruptions as 700 ms | 904 (829–970) | 1500 | 31.9% (26.4%–36.6%) | 28.3% | 651 |
| fu_audio_asr_st_lr | 1500 | 0.211 | same interruptions as 700 ms | 907 (845–965) | 1500 | 31.5% (27.3%–35.1%) | 27.7% | 657 |
| fu_audio_asrp_lgbm | 1500 | 0.214 | same interruptions as 700 ms | 870 (822–925) | 1500 | 31.5% (26.9%–35.4%) | 27.7% | 657 |
| fu_audio_asrp_lr | 1500 | 0.226 | same interruptions as 700 ms | 874 (811–929) | 1500 | 30.8% (25.5%–35.1%) | 27.0% | 668 |
| fu_audio_asrp_st_lgbm | 1500 | 0.217 | same interruptions as 700 ms | 869 (820–921) | 1500 | 30.8% (25.8%–34.8%) | 26.8% | 668 |
| fu_audio_asrp_st_lr | 1500 | 0.226 | same interruptions as 700 ms | 872 (824–918) | 1500 | 31.1% (26.1%–35.2%) | 27.3% | 663 |
| fu_audio_asrp_st_meta_lr | 1500 | 0.221 | same interruptions as 700 ms | 860 (802–921) | 1500 | 30.0% (24.3%–34.6%) | 26.0% | 679 |
| fu_audio_lgbm | 1500 | 0.221 | same interruptions as 700 ms | 942 (888–994) | 1500 | 31.7% (26.6%–35.9%) | 27.4% | 655 |
| fu_audio_lr | 1500 | 0.213 | same interruptions as 700 ms | 937 (842–1023) | 1500 | 32.4% (26.0%–38.4%) | 28.5% | 643 |
| fu_audio_manual_lgbm | 1500 | 0.190 | same interruptions as 700 ms | 620 (565–671) | 200 | 31.3% (26.8%–34.9%) | 27.2% | 661 |
| fu_audio_manual_lgbm-asrtest | 1500 | 0.195 | same interruptions as 700 ms | 959 (880–1031) | 1500 | 32.0% (25.5%–37.6%) | 28.0% | 650 |
| fu_audio_manual_lr | 1500 | 0.221 | same interruptions as 700 ms | 613 (561–659) | 200 | 31.8% (27.8%–35.1%) | 27.8% | 653 |
| fu_audio_manual_lr-asrtest | 1500 | 0.242 | same interruptions as 700 ms | 970 (883–1048) | 1500 | 31.7% (24.6%–38.1%) | 27.6% | 655 |
| fu_audio_manualw_lr | 1500 | 0.184 | same interruptions as 700 ms | 642 (585–699) | 200 | 31.2% (27.1%–34.6%) | 27.4% | 661 |
| fu_audio_manualw_lr-asrtest | 1500 | 0.184 | same interruptions as 700 ms | 642 (585–699) | 200 | 31.2% (27.1%–34.6%) | 27.4% | 661 |
| fu_audio_mfull_lgbm | 1500 | 0.190 | same interruptions as 700 ms | 620 (565–671) | 200 | 31.3% (26.8%–34.9%) | 27.2% | 661 |
| fu_audio_mfull_lgbm-asrtest | 1500 | 0.195 | same interruptions as 700 ms | 959 (880–1031) | 1500 | 32.0% (25.5%–37.6%) | 28.0% | 650 |
| fu_audio_mfull_lr | 1500 | 0.221 | same interruptions as 700 ms | 613 (561–659) | 200 | 31.8% (27.8%–35.1%) | 27.8% | 653 |
| fu_audio_mfull_lr-asrtest | 1500 | 0.242 | same interruptions as 700 ms | 970 (883–1048) | 1500 | 31.7% (24.6%–38.1%) | 27.6% | 655 |
| fu_audio_st_lgbm | 1500 | 0.225 | same interruptions as 700 ms | 906 (853–971) | 1500 | 31.1% (25.9%–35.6%) | 27.0% | 663 |
| fu_audio_st_lr | 1500 | 0.220 | same interruptions as 700 ms | 923 (849–995) | 1500 | 32.7% (26.9%–37.3%) | 28.9% | 640 |
| fu_late_asrp_ft | 1500 | 0.368 | same interruptions as 700 ms | 640 (570–699) | 200 | 33.7% (26.3%–40.1%) | 30.3% | 625 |
| fu_late_audio_asr | 1500 | 0.345 | same interruptions as 700 ms | 926 (847–988) | 1500 | 31.2% (25.9%–35.8%) | 27.0% | 662 |
| fu_late_audio_asrp | 1500 | 0.351 | same interruptions as 700 ms | 878 (811–934) | 1500 | 31.1% (26.0%–35.5%) | 27.1% | 663 |
| fu_late_audio_asrp_ft | 1500 | 0.368 | same interruptions as 700 ms | 639 (569–700) | 200 | 33.8% (26.4%–40.2%) | 30.3% | 624 |
| fu_late_audio_asrp_st | 1500 | 0.361 | same interruptions as 700 ms | 889 (841–943) | 1500 | 30.2% (25.5%–34.1%) | 26.1% | 677 |
| fu_late_audio_asrp_st_ft | 1500 | 0.368 | same interruptions as 700 ms | 641 (572–701) | 200 | 33.6% (26.3%–40.1%) | 30.2% | 625 |
| fu_late_audio_ft | 1500 | 0.385 | same interruptions as 700 ms | 642 (556–725) | 200 | 33.4% (25.7%–41.4%) | 29.9% | 629 |
| fu_late_audio_st | 1500 | 0.366 | same interruptions as 700 ms | 975 (922–1030) | 1500 | 29.7% (25.3%–33.8%) | 25.4% | 684 |
| fu_manual_text_lr | 1500 | 0.230 | same interruptions as 700 ms | 652 (599–696) | 200 | 30.5% (26.8%–33.8%) | 26.3% | 673 |
| fu_manual_text_lr-asrtest | 1500 | 0.235 | same interruptions as 700 ms | 1013 (949–1072) | 1500 | 30.9% (24.6%–36.4%) | 26.6% | 666 |
| fu_manualw_text_lr | 1500 | 0.193 | same interruptions as 700 ms | 675 (619–731) | 200 | 30.6% (26.9%–33.5%) | 26.4% | 671 |
| fu_mfull_text_lr | 1500 | 0.230 | same interruptions as 700 ms | 652 (599–696) | 200 | 30.5% (26.8%–33.8%) | 26.3% | 673 |
| fu_mfull_text_lr-asrtest | 1500 | 0.235 | same interruptions as 700 ms | 1013 (949–1072) | 1500 | 30.9% (24.6%–36.4%) | 26.6% | 666 |
| lgbm | 1500 | 0.221 | same interruptions as 700 ms | 942 (888–994) | 1500 | 31.7% (26.6%–35.9%) | 27.4% | 655 |
| lgbm-ami_headset | 1500 | 0.256 | same interruptions as 700 ms | 976 (902–1045) | 1500 | 35.4% (29.6%–40.7%) | 31.3% | 599 |
| lgbm_text | 1500 | 0.215 | same interruptions as 700 ms | 637 (582–689) | 200 | 30.9% (26.9%–34.2%) | 27.0% | 667 |
| lgbm_text-ami_headset | 1500 | 0.244 | same interruptions as 700 ms | 644 (592–690) | 200 | 32.5% (28.6%–36.2%) | 28.5% | 642 |
| lr | 1500 | 0.213 | same interruptions as 700 ms | 937 (841–1022) | 1500 | 32.5% (26.0%–38.5%) | 28.6% | 643 |
| lr-ami_headset | 1500 | 0.292 | same interruptions as 700 ms | 945 (884–1005) | 1500 | 31.3% (26.1%–35.5%) | 27.2% | 660 |
| lr_text | 1500 | 0.258 | same interruptions as 700 ms | 631 (579–680) | 200 | 30.8% (27.1%–33.9%) | 26.6% | 668 |
| lr_text-ami_headset | 1500 | 0.284 | same interruptions as 700 ms | 670 (623–713) | 200 | 31.8% (27.4%–36.0%) | 28.0% | 652 |
| rf | 1500 | 0.242 | same interruptions as 700 ms | 933 (870–991) | 1500 | 32.5% (26.9%–37.3%) | 28.4% | 642 |
| rf-ami_headset | 1500 | 0.377 | same interruptions as 700 ms | 935 (867–994) | 1500 | 34.4% (29.1%–38.5%) | 30.5% | 615 |
| smartturn_ft_amionly_s0 | 1500 | 0.502 | same interruptions as 700 ms | 637 (549–733) | 200 | 34.2% (25.7%–41.7%) | 30.7% | 617 |
| smartturn_ft_amionly_s1 | 1500 | 0.642 | same interruptions as 700 ms | 665 (601–736) | 200 | 32.7% (25.3%–39.8%) | 29.0% | 639 |
| smartturn_ft_frozen_s0 | 1500 | 0.433 | same interruptions as 700 ms | 682 (629–737) | 200 | 32.7% (26.5%–38.4%) | 29.1% | 639 |
| smartturn_ft_main_s0 | 1500 | 0.382 | same interruptions as 700 ms | 630 (543–714) | 200 | 34.1% (26.2%–42.1%) | 30.6% | 619 |
| smartturn_ft_main_s1 | 1500 | 0.275 | same interruptions as 700 ms | 650 (555–761) | 200 | 36.0% (26.7%–44.8%) | 32.6% | 592 |
| smartturn_ft_n1000_s0 | 1500 | 0.494 | same interruptions as 700 ms | 697 (615–781) | 200 | 35.1% (26.8%–43.6%) | 31.8% | 604 |
| smartturn_ft_n1000_s1 | 1500 | 0.450 | same interruptions as 700 ms | 711 (634–795) | 200 | 34.9% (27.7%–42.3%) | 31.5% | 607 |
| smartturn_ft_n2000_s0 | 1500 | 0.288 | same interruptions as 700 ms | 666 (585–747) | 200 | 34.0% (25.8%–42.9%) | 30.7% | 619 |
| smartturn_ft_n2000_s1 | 1500 | 0.309 | same interruptions as 700 ms | 634 (556–716) | 200 | 35.0% (26.9%–43.0%) | 31.8% | 605 |
| smartturn_ft_n500_s0 | 1500 | 0.135 | same interruptions as 700 ms | 735 (635–838) | 200 | 33.8% (26.6%–42.4%) | 30.0% | 623 |
| smartturn_ft_n500_s1 | 1500 | 0.288 | same interruptions as 700 ms | 801 (736–856) | 200 | 31.7% (26.3%–37.0%) | 28.0% | 655 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 1500 | 0.500 | same interruptions as 700 ms | 838 (782–893) | 200 | 30.0% (23.9%–36.0%) | 25.8% | 680 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.422 | same interruptions as 700 ms | 650 (574–733) | 200 | 34.0% (25.4%–42.3%) | 30.5% | 621 |
| smartturn_ft_whisper_amionly_s1 | 1500 | 0.688 | same interruptions as 700 ms | 627 (535–721) | 200 | 35.3% (26.3%–46.3%) | 31.7% | 601 |
| smartturn_v3 | 1500 | 0.772 | same interruptions as 700 ms | 1048 (993–1107) | 1500 | 32.2% (28.4%–36.4%) | 27.8% | 647 |
| fu_asr_text_lr | 1500 | 0.171 | same latency as 700 ms | 727 (661–788) | 200 | 48.5% (41.9%–54.1%) | 46.2% | 460 |
| fu_asrp_text_lr | 1500 | 0.201 | same latency as 700 ms | 772 (722–815) | 200 | 41.7% (35.5%–47.0%) | 39.0% | 525 |
| fu_asrp_text_meta_lr | 1500 | 0.193 | same latency as 700 ms | 782 (716–843) | 200 | 39.0% (31.4%–46.1%) | 35.9% | 554 |
| fu_audio_asr_lgbm | 1500 | 0.174 | same latency as 700 ms | 689 (630–750) | 200 | 45.8% (39.4%–51.3%) | 43.0% | 484 |
| fu_audio_asr_lr | 1500 | 0.170 | same latency as 700 ms | 658 (590–718) | 200 | 48.1% (41.7%–53.6%) | 45.9% | 465 |
| fu_audio_asr_st_lr | 1500 | 0.172 | same latency as 700 ms | 680 (618–749) | 200 | 45.1% (39.6%–49.6%) | 42.8% | 491 |
| fu_audio_asrp_lgbm | 1500 | 0.185 | same latency as 700 ms | 718 (669–774) | 200 | 40.6% (34.8%–45.4%) | 37.8% | 536 |
| fu_audio_asrp_lr | 1500 | 0.196 | same latency as 700 ms | 697 (640–742) | 200 | 41.5% (35.2%–46.9%) | 38.9% | 526 |
| fu_audio_asrp_st_lgbm | 1500 | 0.186 | same latency as 700 ms | 713 (661–770) | 200 | 39.0% (33.0%–43.8%) | 35.9% | 555 |
| fu_audio_asrp_st_lr | 1500 | 0.199 | same latency as 700 ms | 722 (673–773) | 200 | 39.5% (33.8%–44.1%) | 36.6% | 548 |
| fu_audio_asrp_st_meta_lr | 1500 | 0.201 | same latency as 700 ms | 768 (712–832) | 200 | 35.5% (28.4%–41.0%) | 32.2% | 598 |
| fu_audio_lgbm | 1500 | 0.178 | same latency as 700 ms | 651 (599–708) | 200 | 50.5% (44.4%–55.7%) | 48.5% | 443 |
| fu_audio_lr | 1500 | 0.177 | same latency as 700 ms | 629 (544–710) | 200 | 52.8% (45.2%–59.3%) | 51.4% | 425 |
| fu_audio_manual_lgbm | 1500 | 0.193 | same latency as 700 ms | 659 (601–711) | 200 | 29.2% (25.2%–32.6%) | 24.9% | 692 |
| fu_audio_manual_lgbm-asrtest | 1500 | 0.185 | same latency as 700 ms | 703 (605–787) | 200 | 49.8% (40.5%–57.8%) | 47.7% | 449 |
| fu_audio_manual_lr | 1500 | 0.241 | same latency as 700 ms | 657 (602–706) | 200 | 28.9% (25.4%–31.9%) | 24.6% | 696 |
| fu_audio_manual_lr-asrtest | 1500 | 0.192 | same latency as 700 ms | 709 (617–791) | 200 | 48.8% (40.1%–56.6%) | 46.8% | 458 |
| fu_audio_manualw_lr | 1500 | 0.184 | same latency as 700 ms | 642 (585–699) | 200 | 31.2% (27.1%–34.6%) | 27.4% | 661 |
| fu_audio_manualw_lr-asrtest | 1500 | 0.184 | same latency as 700 ms | 642 (585–699) | 200 | 31.2% (27.1%–34.6%) | 27.4% | 661 |
| fu_audio_mfull_lgbm | 1500 | 0.193 | same latency as 700 ms | 659 (601–711) | 200 | 29.2% (25.2%–32.6%) | 24.9% | 692 |
| fu_audio_mfull_lgbm-asrtest | 1500 | 0.185 | same latency as 700 ms | 703 (605–787) | 200 | 49.8% (40.5%–57.8%) | 47.7% | 449 |
| fu_audio_mfull_lr | 1500 | 0.241 | same latency as 700 ms | 657 (602–706) | 200 | 28.9% (25.4%–31.9%) | 24.6% | 696 |
| fu_audio_mfull_lr-asrtest | 1500 | 0.192 | same latency as 700 ms | 709 (617–791) | 200 | 48.8% (40.1%–56.6%) | 46.8% | 458 |
| fu_audio_st_lgbm | 1500 | 0.187 | same latency as 700 ms | 682 (631–739) | 200 | 44.9% (38.3%–50.3%) | 42.4% | 492 |
| fu_audio_st_lr | 1500 | 0.179 | same latency as 700 ms | 664 (592–738) | 200 | 48.7% (41.7%–54.3%) | 46.8% | 459 |
| fu_late_asrp_ft | 1500 | 0.355 | same latency as 700 ms | 602 (531–663) | 200 | 35.3% (27.5%–42.1%) | 32.0% | 600 |
| fu_late_audio_asr | 1500 | 0.292 | same latency as 700 ms | 661 (604–714) | 200 | 48.1% (41.1%–54.1%) | 45.9% | 464 |
| fu_late_audio_asrp | 1500 | 0.305 | same latency as 700 ms | 688 (633–736) | 200 | 42.7% (36.2%–48.0%) | 40.0% | 514 |
| fu_late_audio_asrp_ft | 1500 | 0.355 | same latency as 700 ms | 605 (535–666) | 200 | 35.3% (27.6%–42.1%) | 32.1% | 600 |
| fu_late_audio_asrp_st | 1500 | 0.321 | same latency as 700 ms | 739 (691–793) | 200 | 39.0% (33.3%–43.8%) | 35.9% | 554 |
| fu_late_audio_asrp_st_ft | 1500 | 0.352 | same latency as 700 ms | 598 (529–659) | 200 | 35.7% (27.9%–42.5%) | 32.5% | 595 |
| fu_late_audio_ft | 1500 | 0.350 | same latency as 700 ms | 567 (490–640) | 200 | 38.5% (30.0%–46.8%) | 35.4% | 560 |
| fu_late_audio_st | 1500 | 0.303 | same latency as 700 ms | 655 (605–715) | 200 | 47.8% (41.8%–52.8%) | 45.6% | 466 |
| fu_manual_text_lr | 1500 | 0.234 | same latency as 700 ms | 667 (612–712) | 200 | 29.4% (25.8%–32.7%) | 25.1% | 688 |
| fu_manual_text_lr-asrtest | 1500 | 0.199 | same latency as 700 ms | 737 (653–814) | 200 | 51.5% (42.6%–59.4%) | 49.2% | 436 |
| fu_manualw_text_lr | 1500 | 0.187 | same latency as 700 ms | 662 (605–719) | 200 | 31.8% (28.0%–34.8%) | 27.8% | 653 |
| fu_mfull_text_lr | 1500 | 0.234 | same latency as 700 ms | 667 (612–712) | 200 | 29.4% (25.8%–32.7%) | 25.1% | 688 |
| fu_mfull_text_lr-asrtest | 1500 | 0.199 | same latency as 700 ms | 737 (653–814) | 200 | 51.5% (42.6%–59.4%) | 49.2% | 436 |
| lgbm | 1500 | 0.178 | same latency as 700 ms | 651 (599–708) | 200 | 50.5% (44.4%–55.7%) | 48.5% | 443 |
| lgbm-ami_headset | 1500 | 0.205 | same latency as 700 ms | 615 (529–690) | 200 | 60.8% (53.5%–67.4%) | 59.5% | 366 |
| lgbm_text | 1500 | 0.212 | same latency as 700 ms | 631 (575–683) | 200 | 31.3% (27.2%–34.8%) | 27.4% | 660 |
| lgbm_text-ami_headset | 1500 | 0.232 | same latency as 700 ms | 615 (566–656) | 200 | 34.9% (30.5%–38.8%) | 31.1% | 607 |
| lr | 1500 | 0.177 | same latency as 700 ms | 630 (545–710) | 200 | 52.8% (45.2%–59.3%) | 51.4% | 424 |
| lr-ami_headset | 1500 | 0.216 | same latency as 700 ms | 627 (561–689) | 200 | 53.9% (45.8%–60.0%) | 52.6% | 416 |
| lr_text | 1500 | 0.271 | same latency as 700 ms | 668 (613–721) | 200 | 29.2% (25.6%–32.1%) | 24.9% | 693 |
| lr_text-ami_headset | 1500 | 0.284 | same latency as 700 ms | 670 (623–713) | 200 | 31.8% (27.4%–36.0%) | 28.0% | 652 |
| rf | 1500 | 0.196 | same latency as 700 ms | 666 (603–729) | 200 | 49.2% (42.3%–55.0%) | 47.2% | 455 |
| rf-ami_headset | 1500 | 0.260 | same latency as 700 ms | 597 (525–658) | 200 | 59.2% (52.5%–65.2%) | 57.9% | 377 |
| smartturn_ft_amionly_s0 | 1500 | 0.506 | same latency as 700 ms | 644 (555–741) | 200 | 34.0% (25.5%–41.5%) | 30.5% | 620 |
| smartturn_ft_amionly_s1 | 1500 | 0.606 | same latency as 700 ms | 625 (561–692) | 200 | 34.8% (26.9%–42.2%) | 31.4% | 608 |
| smartturn_ft_frozen_s0 | 1500 | 0.388 | same latency as 700 ms | 628 (573–689) | 200 | 36.1% (29.6%–41.9%) | 32.7% | 591 |
| smartturn_ft_main_s0 | 1500 | 0.344 | same latency as 700 ms | 575 (496–650) | 200 | 37.6% (29.4%–45.8%) | 34.4% | 571 |
| smartturn_ft_main_s1 | 1500 | 0.239 | same latency as 700 ms | 608 (517–717) | 200 | 38.5% (28.6%–47.2%) | 35.3% | 561 |
| smartturn_ft_n1000_s0 | 1500 | 0.444 | same latency as 700 ms | 624 (548–711) | 200 | 38.6% (29.9%–47.5%) | 35.6% | 559 |
| smartturn_ft_n1000_s1 | 1500 | 0.388 | same latency as 700 ms | 599 (530–673) | 200 | 41.8% (33.3%–49.7%) | 39.3% | 523 |
| smartturn_ft_n2000_s0 | 1500 | 0.249 | same latency as 700 ms | 606 (529–688) | 200 | 36.7% (28.1%–45.9%) | 33.6% | 583 |
| smartturn_ft_n2000_s1 | 1500 | 0.295 | same latency as 700 ms | 616 (538–698) | 200 | 35.7% (27.6%–44.0%) | 32.6% | 595 |
| smartturn_ft_n500_s0 | 1500 | 0.072 | same latency as 700 ms | 604 (510–702) | 200 | 40.2% (32.3%–49.3%) | 37.1% | 540 |
| smartturn_ft_n500_s1 | 1500 | 0.088 | same latency as 700 ms | 603 (550–655) | 200 | 41.4% (35.2%–46.9%) | 38.8% | 528 |
| smartturn_ft_whisper_amionly_lr1e4_s0 | 1500 | 0.413 | same latency as 700 ms | 667 (614–724) | 200 | 41.4% (33.5%–48.4%) | 38.5% | 528 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.409 | same latency as 700 ms | 631 (556–715) | 200 | 34.7% (25.9%–43.2%) | 31.2% | 610 |
| smartturn_ft_whisper_amionly_s1 | 1500 | 0.665 | same latency as 700 ms | 598 (509–691) | 200 | 36.6% (27.7%–47.7%) | 33.3% | 584 |
| smartturn_v3 | 1500 | 0.280 | same latency as 700 ms | 722 (672–786) | 200 | 50.3% (45.1%–55.7%) | 48.0% | 445 |

![latency vs interruptions](eval_ami_array.png)
