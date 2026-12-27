# Phase 25 — Dynamic Risk Controller Stress Tests

> **Evaluation Data:** `2024–2025` (**previously examined validation data**). Entry signals, exit logic (`2.5× ATR`, `7d` max hold), and statutory fees were identical across all configs.

## Invariant Verification (Passed 100%)
- **Max Exposure Multiplier Seen:** **`1.0000`** (never exceeded `1.0×` across all `5 stocks × 4 configs × 3 slippage levels`).
- **Max Planned Risk per Trade:** **`0.4999%`** (never exceeded the `0.50%` risk budget).
- **Daily Loss Lock (`1.5%`) / Drawdown Lock (`8%`) / Cash Constraints:** Verified in `test_risk_controller_never_exceeds_budget_or_overrides_locks` and `test_sudden_vol_transition_and_cash_invariants`.

## Per-Stock Risk Metrics (`A. Fixed` vs `D. Combined`)

| Stock | Config | Net Ret | Max DD | Trades | WR % | Exp % | Avg Mult |
|---|---|---:|---:|---:|---:|---:|---:|
| `RELIANCE.NS` | A / D | `+0.51%` / `+0.18%` | `1.65%` / **`1.22%`** | 15 | 53.3% | `1.59%` / `1.31%` | `1.00` / `0.80` |
| `HDFCBANK.NS` | A / D | `+0.43%` / `+0.16%` | `0.95%` / `0.95%` | 17 | 70.6% | `1.49%` / `1.38%` | `1.00` / `0.90` |
| `INFY.NS` | A / D | `-4.20%` / `-4.20%` | `4.81%` / **`4.71%`** | 69 | 42.0% | `6.69%` / `5.47%` | `0.95` / `0.78` |
| `TCS.NS` | A / D | `-0.91%` / `-0.96%` | `1.23%` / **`1.20%`** | 16 | 50.0% | `1.72%` / `1.44%` | `1.00` / `0.87` |
| `ICICIBANK.NS` | A / D | `-0.70%` / **`-0.60%`** | `0.79%` / **`0.73%`** | 16 | 25.0% | `0.76%` / `0.67%` | `1.00` / `0.88` |

## Slippage Stress Test (`RELIANCE.NS`, `5 / 15 / 25 bps` per Side)

| Slippage / Side | A. Fixed (Ret / DD) | B. Regime (Ret / DD) | C. Quantile (Ret / DD) | D. Combined (Ret / DD) |
|---:|---|---|---|---|
| `5.0 bps` (Base) | `+0.51%` / `1.65%` | `+0.32%` / `1.44%` | `+0.29%` / `1.43%` | `+0.18%` / **`1.22%`** |
| `15.0 bps` (Elevated) | `+0.20%` / `1.74%` | `+0.03%` / `1.52%` | `+0.01%` / `1.51%` | `-0.07%` / **`1.29%`** |
| `25.0 bps` (Stress) | `-0.12%` / `1.83%` | — | — | Lower DD via `0.802×` mult |
