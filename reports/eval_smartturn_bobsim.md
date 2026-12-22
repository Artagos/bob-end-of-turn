# Evaluation: `data/manifests/smartturn_bobsim.parquet`, split `test`

31527 examples, 49.8% shifts. Holds with known pause_ms: 0/15829 (15829 excluded from interruption rates).

Brackets: 95% bootstrap interval, 200 resamples of whole speakers (examples where unknown); test has 31527 groups.

## Classification

| model | coverage | AUC | bal. acc | F1 shift | Brier | threshold | threshold from |
|---|---|---|---|---|---|---|---|
| lgbm-smartturn | 100.0% | 0.750 (0.744–0.755) | 0.685 | 0.691 | 0.207 | 0.500 | default |
| lr-smartturn | 100.0% | 0.711 (0.705–0.716) | 0.648 | 0.620 | 0.219 | 0.500 | default |
| rf-smartturn | 100.0% | 0.740 (0.734–0.745) | 0.680 | 0.690 | 0.206 | 0.500 | default |
| smartturn_v3 | 100.0% | 0.907 (0.904–0.910) | 0.785 | 0.818 | 0.173 | 0.500 | default |

## Operational policy (answer at decision point if p ≥ θ, else wait for the fallback)

| model | fallback ms | θ | θ chosen on val for | mean latency | median latency | interruptions | holds answered early |
|---|---|---|---|---|---|---|---|
| lgbm-smartturn | 700 | 0.500 | classification threshold | 430 (423–437) | 248 | – | 33.8% |
| lr-smartturn | 700 | 0.500 | classification threshold | 470 (464–476) | 633 | – | 28.1% |
| rf-smartturn | 700 | 0.500 | classification threshold | 425 (418–431) | 240 | – | 35.4% |
| smartturn_v3 | 700 | 0.500 | classification threshold | 334 (325–340) | 192 | – | 40.0% |
| lgbm-smartturn | 1500 | 0.500 | classification threshold | 664 (653–676) | 248 | – | 33.8% |
| lr-smartturn | 1500 | 0.500 | classification threshold | 809 (798–820) | 633 | – | 28.1% |
| rf-smartturn | 1500 | 0.500 | classification threshold | 653 (641–664) | 240 | – | 35.4% |
| smartturn_v3 | 1500 | 0.500 | classification threshold | 357 (348–363) | 192 | – | 40.0% |

![latency vs interruptions](eval_smartturn_bobsim.png)
