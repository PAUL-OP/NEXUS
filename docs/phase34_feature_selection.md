# Phase 34 — Feature Selection Report

**Evaluation:** 5-stock NSE mean, strict 3-way maturity-purged chronological splits (`55% train / 15% cal / 30% eval`). CatBoost excluded.

| Feature Set | `# Features` | 5d Dir Bal Acc ↑ (`XGB_base`) | 5d Dir Log Loss ↓ (`XGB_base`) | 5d Vol MAE ↓ (`Ridge`) | 5d Vol Spearman `ρ` ↑ (`Ridge`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `A_orig5` *(prod baseline)* | `5` | `0.3591` | `1.0588` | `0.0694` | `0.2313` |
| **`B_minus_vp`** *(drop `factor_volume_pressure`)* | `4` | **`0.3609`** | `1.0566` | `0.0692` | **`0.2386`** |
| **`C_vol_focused`** | `4` | `0.3404` | **`1.0548`** | **`0.0687`** | `0.2162` |
| `D_dir_nifty_rs20` | `6` | `0.3592` | `1.0595` | `0.0699` | `0.2192` |
| `E_combined_8` | `8` | `0.3516` | `1.0669` | `0.0696` | `0.2082` |

## Findings
1. **`B_minus_vp` strictly dominates `A_orig5`** across **all 4 metrics** (directional accuracy, directional log loss, volatility MAE, and volatility rank correlation).
2. **`C_vol_focused`** (`factor_volatility`, `factor_market_regime`, `cand_range_pct`, `cand_vix_chg_5`) achieves the **lowest volatility MAE (`0.0687`)** and lowest directional log loss (`1.0548`), making it the strongest compact volatility set.
3. Adding `cand_nifty_rs_20` alone (`D`) or all 3 candidates together (`E`) adds noise/overfitting on `~550–850` daily rows per stock.
