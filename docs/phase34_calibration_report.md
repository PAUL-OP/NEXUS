# Phase 34 — Calibration Report (`XGB_base`, 5-Session Directional)

**Split:** Strict chronological 3-way maturity-purged split (`55% train / 15% cal / 30% eval`), 5-stock NSE mean.  
**Plot:** `experiments/phase34_refinement/plots/02_calibration_ece.png`

| Calibration Method | Log Loss ↓ | Brier ↓ | ECE ↓ | Notes |
| --- | ---: | ---: | ---: | --- |
| **`platt`** | **`1.0404`** | **`0.6346`** | `0.0951` | Lowest Log Loss & Brier |
| **`temperature`** *(mean `T* = 1.507`)* | `1.0519` | `0.6422` | **`0.0717`** | Lowest ECE, single-parameter, zero overfit |
| `raw` *(uncalibrated)* | `1.0741` | `0.6576` | `0.1178` | Baseline |
| `isotonic` *(prod method)* | `1.7540` | `0.6888` | `0.1425` | Severely overfits small chronological cal splits (~100–150 rows) |

## Takeaway
On small chronological calibration splits, **single-parameter `temperature` scaling (`T* = 1.507`)** and **`platt` scaling** both dramatically outperform `isotonic` regression. No production calibration config was modified automatically.
