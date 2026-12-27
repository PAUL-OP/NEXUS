# Phase 31 — Target Variable & Horizon Investigation

**Round-Trip NSE Delivery Cost Used:** `0.370%` (including slippage)

---

## 1. Production 5-Session Target Class Balance (`RELIANCE.NS`)

| Class | Count | Share % |
| --- | ---: | ---: |
| `SELL` | `518` | `42.56%` |
| `BUY` | `437` | `35.91%` |
| `HOLD` | `262` | `21.53%` |

## 2. Horizon Comparison (`RELIANCE.NS`, Open `T+1` → Open `T+1+H`)

| Horizon (`H`) | `N` | Mean Gross % | Mean Net % | `% Gross > 0` | `% Net > 0` (`Gross > 0.37%`) | Mean `|Move|` % | Cost / `|Move|` Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1 session** | `1,221` | `+0.018%` | `-0.353%` | `49.63%` | `37.26%` | `1.082%` | **`0.342` (34.2%!)** |
| **3 sessions** | `1,219` | `+0.050%` | `-0.320%` | `50.62%` | `43.07%` | `1.888%` | `0.196` (19.6%) |
| **5 sessions** *(prod)* | `1,217` | `+0.081%` | `-0.289%` | `51.03%` | `45.69%` | `2.434%` | `0.152` (15.2%) |
| **10 sessions** | `1,212` | `+0.187%` | `-0.183%` | `50.99%` | `48.02%` | `3.453%` | **`0.107` (10.7%)** |

## 3. Assessment of Alternative Experimental Targets

| Candidate Target | Feasibility | Verdict |
| --- | --- | --- |
| Current 3-class `BUY/SELL/HOLD` (5d) | Production baseline | **Noisy & imbalanced** (`HOLD` only `21.53%`); forces arbitrary thresholds around zero. |
| **Future Realized Volatility / Risk Regime** (5d–10d) | Very High | **Strongest empirical signal** (`ρ` up to `-0.264` on 5/5 stocks). Best for position sizing/risk gates. |
| **10-session Binary `P(net_return > 0)`** | High | Cuts cost-to-move drag from `15.2%` to **`10.7%`** and balances base rate closer to `48%`. |
| **Directional Return Regression** (5d–10d) | Moderate | Useful for ranking/cross-sectional strength, avoids hard class boundaries, but low SNR. |
| **1-session Classification** | Low | **Infeasible under `0.37%` RT delivery costs** (`34.2%` of average move eaten by costs). |
| **Risk-Adjusted Outcome (Return / ATR)** | Moderate | Worth testing alongside 10d horizon to stabilize variance across volatility regimes. |

> Do **not** replace the production target automatically. Benchmark any new target strictly in a separate experimental branch with label-maturity purging.
