# Phase 32 — Task B: Volatility Prediction Results (5-Session Realized Vol)

**Target:** Forward 5-session annualized realized volatility (`fwd_rv_5`).  
**Evaluation:** Mean across all 5 NSE stocks, strict maturity-purged chronological `70/30` split.

| Model | MAE ↓ | RMSE ↓ | R² ↑ | Spearman `ρ` ↑ | Fit Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`Ridge`** | **`0.0694`** | **`0.0912`** | **`-0.0679`** | `+0.2310` | **`6.9`** |
| `RandomForestReg` | `0.0698` | `0.0923` | `-0.0806` | **`+0.2385`** | `599.3` |
| `XGBRegressor` | `0.0698` | `0.0919` | `-0.0729` | `+0.2120` | `76.7` |
| `Baseline_TrainMean` | `0.0710` | `0.0929` | `-0.1062` | `0.0000` | `0.0` |
| `HistGradientBoostingReg` | `0.0711` | `0.0931` | `-0.1069` | `+0.1912` | `173.6` |
| `GradientBoostingReg` | `0.0717` | `0.0938` | `-0.1210` | `+0.2150` | `281.4` |
| `Baseline_HistRV20` | `0.0756` | `0.1007` | `-0.2492` | `+0.1592` | `0.0` |

**Findings:**
- **Task B is a clear win:** `Ridge`, `RandomForestReg`, and `XGBRegressor` all beat **both** `Baseline_TrainMean` and `Baseline_HistRV20` on MAE, RMSE, R², and Spearman rank correlation.
- With the focused 4-feature volatility subset `F_G_vol_focused` (`factor_volatility`, `factor_market_regime`, `cand_range_pct`, `cand_vix_chg_5`), `Ridge` MAE improved further to **`0.0687`**.
- Note: negative R² reflects regime level shifts between train and eval periods, yet **rank ordering (`ρ = +0.231` to `+0.239`) is consistently useful for relative risk scaling**.
