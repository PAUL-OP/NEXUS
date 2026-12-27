# Phase 34 — Cost-Aware Trade Quality Analysis

**Model:** L2 `LogisticRegression` (`C=0.25`, `A_orig5`). **Costs:** `0.370%` RT NSE delivery cost including slippage.  
**Targets Compared:**
- `bin_net_pos`: `gross_return > rt_cost`
- `bin_margin`: `gross_return > rt_cost + 0.50%` (safety-margin filter)

| Horizon | Target | ROC-AUC ↑ | Brier ↓ | Mean Trades | Mean Net % | Mean MaxDD % | Win Rate % |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`5`** | **`bin_margin`** | **`0.5486`** | **`0.2375`** | **`15.2`** | **`+1.266%`** | **`9.472%`** | **`52.18%`** |
| `5` | `bin_net_pos` | `0.5216` | `0.2527` | `37.2` | `-9.614%` | `19.756%` | `45.18%` |
| `10` | `bin_margin` | `0.5325` | `0.2526` | `21.8` | `-7.462%` | `19.312%` | `48.71%` |
| `10` | `bin_net_pos` | `0.5353` | `0.2550` | `26.6` | `-9.804%` | `22.832%` | `47.81%` |

## Honest Interpretation
- Requiring a **`+0.50%` safety margin above round-trip costs** at `5d` (`bin_margin`) dramatically cut trade count (`37.2 → 15.2`), halved MaxDD (`19.76% → 9.47%`), and turned mean simulated return positive (`+1.266%`).
- **Critical Caution:** Sample size is small (`15.2` trades/stock mean) and historical data has been previously examined. Treat `5d bin_margin` strictly as a **promising Phase 35 prospective paper-trading hypothesis**, NOT a validated profitable production strategy.
