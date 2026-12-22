# Evaluation: `data/manifests/ami_array.parquet`, split `test`

10175 examples, 25.1% shifts. Holds with known pause_ms: 7617/7617 (0 excluded from interruption rates).

Dropped 1513 examples whose clip contains the next speaker (`--drop-leak`). Brackets: 95% bootstrap interval, 1000 resamples of whole speakers; test has 16 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| smartturn_v3 | 100.0% | 0.590 (0.568–0.612) | 0.574 | 0.430 | 0.324 | 0.034 | val |
| smartturn_v3_fp32 | 20.2% | 0.603 (0.571–0.634) | 0.593 | 0.344 | 0.270 | 0.015 | val |
| lr | 100.0% | 0.609 (0.580–0.644) | 0.577 | 0.400 | 0.187 | 0.197 | val |
| rf | 100.0% | 0.616 (0.597–0.641) | 0.584 | 0.426 | 0.185 | 0.185 | val |
| lgbm | 100.0% | 0.619 (0.600–0.644) | 0.585 | 0.425 | 0.186 | 0.175 | val |
| lr_text | 100.0% | 0.757 (0.724–0.793) | 0.698 | 0.537 | 0.161 | 0.232 | val |
| smartturn_ft_amionly_s0 | 100.0% | 0.740 (0.706–0.784) | 0.683 | 0.519 | 0.200 | 0.416 | val |
| smartturn_ft_frozen_s0 | 100.0% | 0.732 (0.705–0.763) | 0.673 | 0.508 | 0.183 | 0.269 | val |
| smartturn_ft_main_s0 | 100.0% | 0.740 (0.711–0.776) | 0.684 | 0.520 | 0.174 | 0.293 | val |
| smartturn_ft_main_s1 | 100.0% | 0.719 (0.682–0.761) | 0.672 | 0.507 | 0.187 | 0.138 | val |
| smartturn_ft_whisper_amionly_s0 | 100.0% | 0.735 (0.701–0.775) | 0.684 | 0.519 | 0.210 | 0.338 | val |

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
| lgbm | 700 | 0.475 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lr | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| lr_text | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| rf | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_amionly_s0 | 700 | 0.929 | same interruptions as 700 ms | 697 (695–699) | 700 | 28.8% (25.8%–32.2%) | 0.2% | 698 |
| smartturn_ft_frozen_s0 | 700 | 0.973 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s0 | 700 | 0.959 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_main_s1 | 700 | 0.983 | same interruptions as 700 ms | 700 (699–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_ft_whisper_amionly_s0 | 700 | 0.890 | same interruptions as 700 ms | 699 (698–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_v3 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 28.7% (25.7%–32.1%) | 0.0% | 700 |
| smartturn_v3_fp32 | 700 | 1.000 | same interruptions as 700 ms | 700 (700–700) | 700 | 27.7% (23.7%–30.7%) | 0.0% | 717 |
| lgbm | 1500 | 0.221 | same interruptions as 700 ms | 942 (888–994) | 1500 | 31.7% (26.6%–35.9%) | 27.4% | 655 |
| lr | 1500 | 0.213 | same interruptions as 700 ms | 937 (841–1022) | 1500 | 32.5% (26.0%–38.5%) | 28.6% | 643 |
| lr_text | 1500 | 0.258 | same interruptions as 700 ms | 631 (579–680) | 200 | 30.8% (27.1%–33.9%) | 26.6% | 668 |
| rf | 1500 | 0.242 | same interruptions as 700 ms | 933 (870–991) | 1500 | 32.5% (26.9%–37.3%) | 28.4% | 642 |
| smartturn_ft_amionly_s0 | 1500 | 0.502 | same interruptions as 700 ms | 637 (549–733) | 200 | 34.2% (25.7%–41.7%) | 30.7% | 617 |
| smartturn_ft_frozen_s0 | 1500 | 0.433 | same interruptions as 700 ms | 682 (629–737) | 200 | 32.7% (26.5%–38.4%) | 29.1% | 639 |
| smartturn_ft_main_s0 | 1500 | 0.382 | same interruptions as 700 ms | 630 (543–714) | 200 | 34.1% (26.2%–42.1%) | 30.6% | 619 |
| smartturn_ft_main_s1 | 1500 | 0.275 | same interruptions as 700 ms | 650 (555–761) | 200 | 36.0% (26.7%–44.8%) | 32.6% | 592 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.422 | same interruptions as 700 ms | 650 (574–733) | 200 | 34.0% (25.4%–42.3%) | 30.5% | 621 |
| smartturn_v3 | 1500 | 0.772 | same interruptions as 700 ms | 1048 (993–1107) | 1500 | 32.2% (28.4%–36.4%) | 27.8% | 647 |
| smartturn_v3_fp32 | 1500 | 0.495 | same interruptions as 700 ms | 1116 (1006–1210) | 1500 | 28.9% (24.7%–33.3%) | 24.2% | 696 |
| lgbm | 1500 | 0.178 | same latency as 700 ms | 651 (599–708) | 200 | 50.5% (44.4%–55.7%) | 48.5% | 443 |
| lr | 1500 | 0.177 | same latency as 700 ms | 630 (545–710) | 200 | 52.8% (45.2%–59.3%) | 51.4% | 424 |
| lr_text | 1500 | 0.271 | same latency as 700 ms | 668 (613–721) | 200 | 29.2% (25.6%–32.1%) | 24.9% | 693 |
| rf | 1500 | 0.196 | same latency as 700 ms | 666 (603–729) | 200 | 49.2% (42.3%–55.0%) | 47.2% | 455 |
| smartturn_ft_amionly_s0 | 1500 | 0.506 | same latency as 700 ms | 644 (555–741) | 200 | 34.0% (25.5%–41.5%) | 30.5% | 620 |
| smartturn_ft_frozen_s0 | 1500 | 0.388 | same latency as 700 ms | 628 (573–689) | 200 | 36.1% (29.6%–41.9%) | 32.7% | 591 |
| smartturn_ft_main_s0 | 1500 | 0.344 | same latency as 700 ms | 575 (496–650) | 200 | 37.6% (29.4%–45.8%) | 34.4% | 571 |
| smartturn_ft_main_s1 | 1500 | 0.239 | same latency as 700 ms | 608 (517–717) | 200 | 38.5% (28.6%–47.2%) | 35.3% | 561 |
| smartturn_ft_whisper_amionly_s0 | 1500 | 0.409 | same latency as 700 ms | 631 (556–715) | 200 | 34.7% (25.9%–43.2%) | 31.2% | 610 |
| smartturn_v3 | 1500 | 0.280 | same latency as 700 ms | 722 (672–786) | 200 | 50.3% (45.1%–55.7%) | 48.0% | 445 |
| smartturn_v3_fp32 | 1500 | 0.038 | same latency as 700 ms | 729 (603–855) | 200 | 45.9% (39.9%–51.6%) | 43.9% | 483 |

![latency vs interruptions](eval_ft_ami_array.png)
