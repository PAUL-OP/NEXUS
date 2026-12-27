# Phase 32 — Task A: Directional Prediction Results (5-Session 3-Class)

**Target:** Existing production `BUY / HOLD / SELL` labels (`Open(T+1)` → `Open(T+6)` net of `0.370%` RT cost).  
**Features:** Existing 5 causal factors (`F_A_base5`).  
**Evaluation:** Mean across all 5 NSE stocks, strict maturity-purged chronological `70/30` split.

| Model | Balanced Accuracy | Macro F1 | Log Loss | Brier (Multiclass) | Fit Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ExtraTrees` | `0.3544` | `0.2956` | **`1.0778`** | **`0.6533`** | `361.2` |
| `MLP` | `0.3337` | `0.2874` | `1.0877` | `0.6597` | `156.3` |
| `LogisticRegression` | `0.3549` | `0.2950` | `1.0899` | `0.6610` | **`16.5`** |
| `RandomForest` | `0.3490` | `0.2917` | `1.0981` | `0.6677` | `582.1` |
| `XGBoost` *(prod baseline)* | **`0.3620`** | **`0.3199`** | `1.1096` | `0.6741` | `318.2` |
| `HistGradientBoosting` | `0.3443` | `0.3126` | `1.1930` | `0.7197` | `395.4` |

**Findings:**
- Random 3-class balanced accuracy is `0.3333`. `XGBoost` leads slightly (`0.3620`, `+2.87 pp`), but its probability calibration (`log_loss = 1.1096`) is worse than simpler models (`ExtraTrees 1.0778`, `LogisticRegression 1.0899`).
- `HistGradientBoosting` overfits badly on `~700–850` training rows (`log_loss = 1.1930`).
- **Conclusion:** No classifier shows strong, well-calibrated directional edge on the 5-factor 5-session task.
