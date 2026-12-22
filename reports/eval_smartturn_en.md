# Evaluation: `data/manifests/smartturn.parquet`, split `test`

7820 examples, 49.0% shifts. Holds with known pause_ms: 0/3987 (3987 excluded from interruption rates).

Subset `language == 'en'`: kept 39459/70915 examples (val and test). Brackets: 95% bootstrap interval, 200 resamples of whole speakers (examples where unknown); test has 7820 groups. `smartturn_v3`: val not used (in its training data), threshold 0.5. `smartturn_v3_fp32`: val not used (in its training data), threshold 0.5. `smartturn_v3_trim200`: val not used (in its training data), threshold 0.5.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| lgbm | 100.0% | 0.865 (0.857–0.872) | 0.785 | 0.792 | 0.149 | 0.449 | val |
| lr | 100.0% | 0.775 (0.765–0.784) | 0.706 | 0.720 | 0.194 | 0.429 | val |
| rf | 100.0% | 0.849 (0.841–0.857) | 0.772 | 0.779 | 0.160 | 0.467 | val |
| smartturn_v3_fp32 | 100.0% | 0.986 (0.984–0.988) | 0.947 | 0.946 | 0.043 | 0.500 | default |
| smartturn_v3 | 100.0% | 0.983 (0.981–0.985) | 0.943 | 0.942 | 0.046 | 0.500 | default |
| smartturn_v3_trim200 | 100.0% | 0.981 (0.978–0.983) | 0.937 | 0.937 | 0.049 | 0.500 | default |

## Operational policy (answer at decision point if p ≥ θ, else wait for the fallback)

| model | fallback ms | θ | θ chosen on val for | mean latency | median latency | interruptions | holds answered early |
|---|---|---|---|---|---|---|---|
| lgbm | 700 | 0.449 | classification threshold | 730 (714–747) | 700 | – | 26.4% |
| lr | 700 | 0.429 | classification threshold | 724 (708–745) | 700 | – | 36.7% |
| rf | 700 | 0.467 | classification threshold | 723 (707–739) | 700 | – | 28.1% |
| smartturn_v3 | 700 | 0.500 | classification threshold | 747 (730–768) | 800 | – | 7.5% |
| smartturn_v3_fp32 | 700 | 0.500 | classification threshold | 752 (735–772) | 800 | – | 5.8% |
| smartturn_v3_trim200 | 700 | 0.500 | classification threshold | 745 (726–764) | 792 | – | 7.5% |
| lgbm | 1500 | 0.449 | classification threshold | 862 (845–883) | 896 | – | 26.4% |
| lr | 1500 | 0.429 | classification threshold | 902 (881–924) | 896 | – | 36.7% |
| rf | 1500 | 0.467 | classification threshold | 863 (846–883) | 896 | – | 28.1% |
| smartturn_v3 | 1500 | 0.500 | classification threshold | 779 (761–800) | 832 | – | 7.5% |
| smartturn_v3_fp32 | 1500 | 0.500 | classification threshold | 790 (771–810) | 848 | – | 5.8% |
| smartturn_v3_trim200 | 1500 | 0.500 | classification threshold | 785 (765–806) | 832 | – | 7.5% |

![latency vs interruptions](eval_smartturn_en.png)
