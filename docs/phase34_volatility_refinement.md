# Phase 34 — Volatility Model Refinement (`C_vol_focused`)

**Features:** `factor_volatility`, `factor_market_regime`, `cand_range_pct`, `cand_vix_chg_5`.  
**Evaluation:** 5-stock NSE mean, strict maturity-purged chronological splits. CatBoost excluded.

| Horizon | Model | MAE ↓ | RMSE ↓ | `R²` ↑ | Spearman `ρ` ↑ |
| ---: | --- | ---: | ---: | ---: | ---: |
| `5` | `Baseline_HistRV20` | `0.0756` | `0.1007` | `-0.2492` | `0.1592` |
| `5` | `Baseline_TrainMean` | `0.0711` | `0.0930` | `-0.1089` | `0.0000` |
| `5` | **`Ridge`** | **`0.0687`** | **`0.0907`** | **`-0.0457`** | **`0.2161`** |
| `5` | `HistGBReg` | `0.0692` | `0.0909` | `-0.0486` | `0.1465` |
| `5` | `XGBRegressor` | `0.0706` | `0.0927` | `-0.0965` | `0.1310` |
| `5` | `RandomForestReg` | `0.0713` | `0.0933` | `-0.1064` | `0.1409` |
| `10` | `Baseline_HistRV20` | `0.0612` | `0.0809` | `-0.3256` | `0.2168` |
| `10` | `Baseline_TrainMean` | `0.0597` | `0.0750` | `-0.2116` | `0.0000` |
| `10` | **`Ridge`** | **`0.0565`** | `0.0719` | `-0.0972` | **`0.2726`** |
| `10` | `HistGBReg` | **`0.0565`** | **`0.0717`** | **`-0.0940`** | `0.2119` |
| `10` | `XGBRegressor` | `0.0578` | `0.0729` | `-0.1378` | `0.1703` |
| `10` | `RandomForestReg` | `0.0597` | `0.0757` | `-0.2497` | `0.1826` |
| `20` | `Baseline_HistRV20` | `0.0516` | `0.0679` | `-0.5778` | `0.2677` |
| `20` | `Baseline_TrainMean` | `0.0501` | `0.0607` | `-0.3430` | `NaN` |
| `20` | **`Ridge`** | `0.0472` | `0.0575` | `-0.2185` | **`0.3834`** |
| `20` | `HistGBReg` | **`0.0467`** | **`0.0569`** | **`-0.1849`** | `0.3250` |
| `20` | `XGBRegressor` | `0.0477` | `0.0581` | `-0.2463` | `0.2922` |
| `20` | `RandomForestReg` | `0.0485` | `0.0598` | `-0.3435` | `0.2873` |

## Winner
**`Ridge` on `C_vol_focused`** is the clear overall volatility winner: best MAE/RMSE/`R²`/`ρ` at `5d`, tied-best MAE & top `ρ` at `10d`, and top `ρ` (`+0.3834`) at `20d` while remaining fast, linear, and interpretable.
