# Evaluation: `data/manifests/ami_headset.parquet`, split `test`

10175 examples, 25.1% shifts. Holds with known pause_ms: 7617/7617 (0 excluded from interruption rates).

Dropped 1513 examples whose clip contains the next speaker (`--drop-leak`). Brackets: 95% bootstrap interval, 1000 resamples of whole speakers; test has 16 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| smartturn_v3 | 100.0% | 0.623 (0.598–0.652) | 0.599 | 0.441 | 0.292 | 0.051 | val |
| smartturn_v3_fp32 | 20.2% | 0.649 (0.609–0.692) | 0.624 | 0.369 | 0.237 | 0.012 | val |
| lr | 100.0% | 0.707 (0.669–0.741) | 0.662 | 0.496 | 0.173 | 0.190 | val |
| rf | 100.0% | 0.731 (0.698–0.761) | 0.676 | 0.513 | 0.166 | 0.215 | val |
| lgbm | 100.0% | 0.720 (0.686–0.752) | 0.663 | 0.498 | 0.181 | 0.186 | val |
| lr_text | 100.0% | 0.756 (0.720–0.792) | 0.695 | 0.533 | 0.161 | 0.196 | val |
| smartturn_ft_amionly_s0 | 100.0% | 0.803 (0.775–0.836) | 0.734 | 0.581 | 0.172 | 0.417 | val |
| smartturn_ft_frozen_s0 | 100.0% | 0.781 (0.757–0.811) | 0.713 | 0.552 | 0.160 | 0.263 | val |
| smartturn_ft_main_s0 | 100.0% | 0.791 (0.764–0.826) | 0.718 | 0.557 | 0.159 | 0.252 | val |
| smartturn_ft_main_s1 | 100.0% | 0.772 (0.743–0.806) | 0.704 | 0.540 | 0.172 | 0.095 | val |
| smartturn_ft_whisper_amionly_s0 | 100.0% | 0.785 (0.753–0.820) | 0.713 | 0.549 | 0.181 | 0.266 | val |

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
| lgbm | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lr | 700 | 0.860 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lr_text | 700 | 0.797 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| rf | 700 | 0.655 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_amionly_s0 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_frozen_s0 | 700 | 0.981 | same interruptions as 700 ms | 699 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s0 | 700 | 0.957 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s1 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_s0 | 700 | 0.893 | same interruptions as 700 ms | 698 (696–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_v3 | 700 | 0.988 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.8%–32.2%) | 0.1% | 699 |
| smartturn_v3_fp32 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 27.7% (23.7%–30.7%) | 0.0% | 717 |
| lgbm | 1500 | 0.195 | same interruptions as 700 ms | 707 (650–769) | 200 | 32.4% (29.0%–35.4%) | 28.4% | 644 |
| lr | 1500 | 0.210 | same interruptions as 700 ms | 750 (685–814) | 200 | 30.1% (25.9%–33.9%) | 25.7% | 678 |
| lr_text | 1500 | 0.235 | same interruptions as 700 ms | 654 (590–722) | 200 | 30.3% (26.3%–34.0%) | 26.0% | 676 |
| rf | 1500 | 0.232 | same interruptions as 700 ms | 699 (642–744) | 200 | 31.0% (27.0%–35.7%) | 26.8% | 664 |
| smartturn_ft_amionly_s0 | 1500 | 0.372 | same interruptions as 700 ms | 509 (431–589) | 200 | 33.0% (25.8%–40.2%) | 29.3% | 636 |
| smartturn_ft_frozen_s0 | 1500 | 0.281 | same interruptions as 700 ms | 551 (481–619) | 200 | 34.2% (28.9%–39.2%) | 30.8% | 616 |
| smartturn_ft_main_s0 | 1500 | 0.281 | same interruptions as 700 ms | 512 (436–580) | 200 | 35.2% (29.1%–41.9%) | 31.7% | 602 |
| smartturn_ft_main_s1 | 1500 | 0.139 | same interruptions as 700 ms | 537 (448–632) | 200 | 35.6% (28.7%–43.0%) | 32.3% | 597 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.314 | same interruptions as 700 ms | 550 (467–629) | 200 | 32.9% (25.5%–41.5%) | 29.0% | 636 |
| smartturn_v3 | 1500 | 0.480 | same interruptions as 700 ms | 941 (853–1035) | 1500 | 34.4% (29.1%–38.5%) | 30.4% | 614 |
| smartturn_v3_fp32 | 1500 | 0.173 | same interruptions as 700 ms | 882 (751–996) | 1500 | 31.8% (27.4%–36.7%) | 28.3% | 652 |
| lgbm | 1500 | 0.190 | same latency as 700 ms | 643 (590–706) | 200 | 36.7% (32.9%–40.2%) | 33.1% | 583 |
| lr | 1500 | 0.196 | same latency as 700 ms | 696 (634–758) | 200 | 33.3% (28.6%–37.3%) | 29.4% | 631 |
| lr_text | 1500 | 0.246 | same latency as 700 ms | 679 (614–748) | 200 | 28.9% (25.1%–32.4%) | 24.4% | 697 |
| rf | 1500 | 0.214 | same latency as 700 ms | 632 (583–673) | 200 | 35.2% (30.5%–40.3%) | 31.7% | 602 |
| smartturn_ft_amionly_s0 | 1500 | 0.533 | same latency as 700 ms | 639 (539–730) | 200 | 25.7% (20.1%–31.7%) | 21.1% | 754 |
| smartturn_ft_frozen_s0 | 1500 | 0.348 | same latency as 700 ms | 630 (550–705) | 200 | 29.4% (25.0%–33.4%) | 25.2% | 690 |
| smartturn_ft_main_s0 | 1500 | 0.389 | same latency as 700 ms | 609 (517–690) | 200 | 29.0% (23.7%–34.7%) | 24.7% | 695 |
| smartturn_ft_main_s1 | 1500 | 0.187 | same latency as 700 ms | 590 (498–685) | 200 | 32.1% (25.7%–39.0%) | 28.4% | 648 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.395 | same latency as 700 ms | 643 (553–723) | 200 | 27.9% (21.7%–34.9%) | 23.4% | 714 |
| smartturn_v3 | 1500 | 0.140 | same latency as 700 ms | 715 (631–805) | 200 | 45.4% (39.5%–50.1%) | 42.9% | 488 |
| smartturn_v3_fp32 | 1500 | 0.029 | same latency as 700 ms | 676 (558–779) | 200 | 43.9% (38.3%–50.0%) | 41.8% | 502 |

![latency vs interruptions](eval_ft_ami_headset.png)
