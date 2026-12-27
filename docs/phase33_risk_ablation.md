# Phase 33 — Risk-Management Ablation Study

**Controls Enforced on All 5 Variants:**
- Identical recorded entry/exit signals (`data/reports/nexus_decisions.csv` for `RELIANCE.NS`, `data/reports/multi_stock_research/*_decisions.csv` for the other 4 stocks)
- Exact NSE equity delivery transaction costs + `5 bps` slippage per side
- Hard `0.50%` maximum planned risk per trade (`risk_mult ∈ [0.40, 1.00]`, never `> 1.00`)
- Hard `1.50%` daily loss lock and `8.00%` maximum drawdown lock
- Gap-down openings executed at `Open[t]` (not stop price)

## 5-Stock Mean Results

| Variant | Net Return % | Max DD % | Profit Factor | Trades | Avg Trade Net % | Exposure % | Stop Exits | Gap Loss (₹) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V1_FixedATR` *(baseline)* | **`-0.505%`** | `1.015%` | **`0.458`** | `7.0` | **`-0.076%`** | `11.90%` | `2.8` | `₹449.22` |
| `V2_HistRV20_Size` | `-0.589%` | `0.934%` | `0.380` | `7.0` | `-0.082%` | `11.90%` | `2.8` | `₹415.61` |
| `V3_Ridge_Size` | `-0.589%` | `0.956%` | `0.390` | `7.0` | `-0.084%` | `11.90%` | `2.8` | `₹398.71` |
| `V4_Ridge_SizeAndStop` | `-0.702%` | `0.985%` | `0.302` | `6.8` | `-0.095%` | `12.03%` | `2.8` | **`₹327.32`** |
| `V5_ATRPct_Size` | `-0.584%` | **`0.921%`** | `0.385` | `7.0` | `-0.082%` | `11.90%` | `2.8` | `₹406.38` |

## Paired Differences vs `V1_FixedATR` (1,000 Bootstrap Resamples)

| Variant | Mean Δ Net Return % | Mean Δ Max DD % | Stocks Better DD | Stocks Better Return | 95% Bootstrap CI (Δ Max DD %) |
| --- | ---: | ---: | ---: | ---: | --- |
| `V2_HistRV20_Size` | `-0.084%` | `-0.081%` | `3 / 5` | `1 / 5` | `[-0.174, -0.003]` |
| `V3_Ridge_Size` | `-0.085%` | `-0.059%` | **`4 / 5`** | `1 / 5` | **`[-0.135, -0.007]`** |
| `V4_Ridge_SizeAndStop` | `-0.198%` | `-0.031%` | **`4 / 5`** | `1 / 5` | **`[-0.054, -0.012]`** |
| `V5_ATRPct_Size` | `-0.079%` | **`-0.094%`** | `2 / 5` | `1 / 5` | `[-0.231, +0.002]` |

## Interpretation
- **Drawdown Control:** Both `V3_Ridge_Size` (`4/5` stocks, CI `[-0.135, -0.007]`) and `V4_Ridge_SizeAndStop` (`4/5` stocks, CI `[-0.054, -0.012]`) consistently reduced maximum drawdown relative to `V1_FixedATR`.
- **Gap-Loss Reduction:** `V4_Ridge_SizeAndStop` cut mean gap-down losses by **`-27.1%`** (`₹449.22 → ₹327.32`).
- **Net Return Trade-Off:** None of the volatility-sizing variants improved mean net return (`-0.079%` to `-0.198%` worse than `V1_FixedATR`) because cutting size during high-volatility episodes also reduced participation in profitable rebounds (`RELIANCE.NS` `V4` dropped from `-0.014%` to `-0.507%`).
- **Stop-Distance Adaptation (`V4` vs `V3`):** Widening stops from `2.0×` to `2.5× ATR` when `pred_rv > 1.15 × median` cut gap-loss INR (`₹398.71 → ₹327.32`) but hurt net return (`-0.589% → -0.702%`) and profit factor (`0.390 → 0.302`) — **it did not add independent net-return value**.
