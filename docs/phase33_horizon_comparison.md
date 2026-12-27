# Phase 33 — Volatility Horizon Comparison (`5d` vs `10d` vs `20d`)

**Evaluation:** 5-stock NSE mean, strict chronological `70/30` split with explicit `mat_date_h < eval_start` purging (`h ∈ {5, 10, 20}` sessions).  
**Plot:** `experiments/phase33_vol_risk/plots/01_horizon_mae_comparison.png`

| Horizon | Model | MAE ↓ | RMSE ↓ | `R²` ↑ | Spearman `ρ` ↑ |
| ---: | --- | ---: | ---: | ---: | ---: |
| `5` | `Baseline_HistRV20` | `0.0756` | `0.1007` | `-0.2492` | `0.1592` |
| `5` | `Baseline_TrainMean` | `0.0710` | `0.0929` | `-0.1065` | `0.0000` |
| `5` | `RandomForestReg` | `0.0701` | `0.0924` | `-0.0838` | `0.2298` |
| `5` | **`Ridge`** | **`0.0694`** | **`0.0912`** | **`-0.0678`** | **`0.2310`** |
| `5` | `XGBRegressor` | `0.0699` | `0.0919` | `-0.0735` | `0.2105` |
| `10` | `Baseline_HistRV20` | `0.0612` | `0.0809` | `-0.3256` | `0.2168` |
| `10` | `Baseline_TrainMean` | `0.0596` | `0.0749` | `-0.2056` | `0.0000` |
| `10` | `RandomForestReg` | `0.0570` | `0.0744` | `-0.1735` | `0.2917` |
| `10` | `Ridge` | `0.0568` | `0.0723` | `-0.1185` | **`0.3033`** |
| `10` | **`XGBRegressor`** | **`0.0559`** | **`0.0720`** | **`-0.0885`** | `0.2775` |
| `20` | `Baseline_HistRV20` | `0.0516` | `0.0679` | `-0.5778` | `0.2677` |
| `20` | `Baseline_TrainMean` | `0.0498` | `0.0605` | `-0.3284` | `0.0000` |
| `20` | `RandomForestReg` | `0.0474` | `0.0590` | `-0.2517` | `0.3162` |
| `20` | `Ridge` | `0.0485` | `0.0598` | `-0.3117` | **`0.3519`** |
| `20` | **`XGBRegressor`** | **`0.0466`** | **`0.0579`** | **`-0.2006`** | `0.3233` |

## Key Findings
1. **ML models beat BOTH baselines (`TrainMean` and `HistRV20`) at every single horizon (`5d`, `10d`, `20d`).**
2. **Spearman rank correlation strengthens monotonically with horizon:** `Ridge` jumps from `+0.2310` (`5d`) → `+0.3033` (`10d`) → **`+0.3519` (`20d`)** (and **`+0.3661`** with `F_F_minus_vol_press`).
3. **Important Caveat:** Longer-horizon realized volatility is mechanically smoother (fewer extreme spikes), which naturally lowers raw MAE (`0.0694 → 0.0568 → 0.0485`) and increases rank correlation, while overlapping labels reduce effective independent samples (`N_eff ≈ N / h`).
4. **Winner by Horizon:** `Ridge` wins `5d` (`MAE 0.0694`); `XGBRegressor` wins `10d` (`MAE 0.0559`) and `20d` (`MAE 0.0466`), while `Ridge` leads rank correlation across all three horizons.
