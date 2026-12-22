# Evaluation: `data/manifests/smartturn.parquet`, split `test`

31527 examples, 49.8% shifts. Holds with known pause_ms: 0/15829 (15829 excluded from interruption rates).

Dropped 0 examples whose clip contains the next speaker (`--drop-leak`). Brackets: 95% bootstrap interval, 200 resamples of whole speakers (examples where unknown); test has 31527 groups. `smartturn_v3`: val not used (in its training data), threshold 0.5. `smartturn_v3_fp32`: val not used (in its training data), threshold 0.5. `smartturn_v3_trim200`: val not used (in its training data), threshold 0.5.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| lgbm | 100.0% | 0.817 (0.813–0.822) | 0.741 | 0.757 | 0.174 | 0.457 | val |
| lr | 100.0% | 0.743 (0.738–0.749) | 0.673 | 0.707 | 0.206 | 0.421 | val |
| rf | 100.0% | 0.808 (0.804–0.813) | 0.735 | 0.752 | 0.179 | 0.473 | val |
| smartturn_v3_fp32 | 100.0% | 0.983 (0.982–0.983) | 0.937 | 0.937 | 0.050 | 0.500 | default |
| smartturn_v3 | 100.0% | 0.978 (0.977–0.979) | 0.926 | 0.928 | 0.057 | 0.500 | default |
| smartturn_v3_trim200 | 100.0% | 0.977 (0.976–0.979) | 0.926 | 0.927 | 0.057 | 0.500 | default |

## Operational policy (answer at decision point if p ≥ θ, else wait for the fallback)

| model | fallback ms | θ | θ chosen on val for | mean latency | median latency | interruptions | holds answered early |
|---|---|---|---|---|---|---|---|
| lgbm | 700 | 0.457 | classification threshold | 394 (387–400) | 224 | – | 32.6% |
| lr | 700 | 0.421 | classification threshold | 396 (390–402) | 224 | – | 44.5% |
| rf | 700 | 0.473 | classification threshold | 389 (382–396) | 224 | – | 34.2% |
| smartturn_v3 | 700 | 0.500 | classification threshold | 345 (336–350) | 192 | – | 9.6% |
| smartturn_v3_fp32 | 700 | 0.500 | classification threshold | 346 (338–352) | 192 | – | 7.0% |
| smartturn_v3_trim200 | 700 | 0.500 | classification threshold | 345 (336–350) | 192 | – | 9.2% |
| lgbm | 1500 | 0.457 | classification threshold | 547 (537–556) | 224 | – | 32.6% |
| lr | 1500 | 0.421 | classification threshold | 563 (553–573) | 224 | – | 44.5% |
| rf | 1500 | 0.473 | classification threshold | 540 (530–550) | 224 | – | 34.2% |
| smartturn_v3 | 1500 | 0.500 | classification threshold | 386 (376–393) | 192 | – | 9.6% |
| smartturn_v3_fp32 | 1500 | 0.500 | classification threshold | 391 (382–398) | 192 | – | 7.0% |
| smartturn_v3_trim200 | 1500 | 0.500 | classification threshold | 389 (380–397) | 192 | – | 9.2% |

![latency vs interruptions](eval_smartturn.png)
