# Phase 32 — Feature Ablation Study

**Evaluation:** Mean across all 5 NSE stocks, strict maturity-purged chronological `70/30` split.  
- Task A (`dir_bal_acc`, `dir_log_loss`): `XGBoost`  
- Task B (`vol_spearman`, `vol_mae`): `Ridge`

| Feature Set | `# Features` | Dir Bal Acc ↑ | Dir Log Loss ↓ | Vol Spearman `ρ` ↑ | Vol MAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `F_A_base5` *(prod baseline)* | `5` | `0.3620` | `1.1096` | `0.2310` | `0.0694` |
| `F_B_plus_nifty_rs20` | `6` | `0.3589` | `1.1087` | `0.2176` | `0.0699` |
| `F_C_plus_range_pct` | `6` | `0.3562` | **`1.1078`** | `0.2139` | `0.0695` |
| `F_D_plus_vix_chg5` | `6` | `0.3453` | `1.1144` | `0.2370` | `0.0693` |
| `F_E_plus_all3` | `8` | **`0.3621`** | `1.1184` | `0.2083` | `0.0696` |
| `F_F_minus_vol_press` | `4` | `0.3606` | `1.1100` | **`0.2394`** | `0.0693` |
| `F_G_vol_focused` | `4` | `0.3304` | `1.1186` | `0.2155` | **`0.0687`** |

**Takeaways:**
1. **Adding all 3 candidates together (`F_E`) hurts** both directional log loss (`+0.0088`) and volatility rank correlation (`-0.0227`) due to extra noise on small daily samples.
2. **Removing `factor_volume_pressure` (`F_F`)** slightly improved **both** volatility metrics (`ρ: 0.2310 → 0.2394`, `MAE: 0.0694 → 0.0693`) with virtually no loss on directional log loss (`+0.0004`) — confirming Phase 31's finding that it adds minimal independent signal.
3. **`F_G_vol_focused`** (`factor_volatility`, `factor_market_regime`, `cand_range_pct`, `cand_vix_chg_5`) achieved the **lowest volatility MAE (`0.0687`)** across the entire benchmark.
