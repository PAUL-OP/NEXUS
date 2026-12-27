# Phase 32 — Task C: Cost-Aware Trade Quality Results (`P(5d Net > 0)`)

**Target:** Binary indicator `1` if `Open(T+1) → Open(T+6)` return exceeds `0.370%` RT NSE delivery costs + slippage.  
**Execution:** Causal non-overlapping 5-session trades when predicted `P(net > 0) >= 0.50`.  
**Evaluation:** Mean across all 5 NSE stocks, strict maturity-purged chronological `70/30` split.

| Model | ROC-AUC | PR-AUC | Log Loss | Brier | Total Net % | Avg Trade % | Trades | Win Rate % | MaxDD % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HistGradientBoosting` | **`0.5377`** | `0.4660` | `0.7350` | `0.2670` | `-15.66%` | `-0.371%` | `41.8` | `41.4%` | `22.1%` |
| `MLP` | `0.5368` | **`0.4855`** | `0.7095` | `0.2576` | `-14.34%` | `-0.269%` | `46.8` | `45.3%` | `25.7%` |
| `RandomForest` | `0.5352` | `0.4746` | `0.7196` | `0.2612` | `-12.16%` | `-0.254%` | `41.2` | `46.1%` | `20.2%` |
| `XGBoost` | `0.5279` | `0.4653` | `0.7244` | `0.2637` | **`-7.91%`** | **`-0.125%`** | `42.2` | `43.8%` | `22.1%` |
| `LogisticRegression` | `0.5200` | `0.4759` | `0.6991` | `0.2529` | `-10.30%` | `-0.214%` | `37.6` | `45.1%` | `20.1%` |
| `ExtraTrees` | `0.5161` | `0.4600` | **`0.6955`** | **`0.2511`** | `-9.97%` | `-0.183%` | `35.0` | **`46.6%`** | **`20.1%`** |

**Findings:**
- Every model achieved `ROC-AUC` slightly above `0.50` (`0.516–0.538`), **yet every single model produced negative net returns** (`-7.91%` to `-15.66%`) after realistic NSE delivery charges and slippage.
- Higher ROC-AUC (`HistGradientBoosting 0.5377`) actually produced the *worst* trading loss (`-15.66%`) because its probabilities were poorly calibrated (`log_loss = 0.7350`).
- **Conclusion:** Binary cost-aware trade selection at a `0.50` threshold does **not** overcome NSE delivery friction on 5-session horizons.
