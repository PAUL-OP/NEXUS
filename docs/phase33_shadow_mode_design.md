# Phase 33 — Prospective Shadow-Mode Design (Historical Replay Log)

**Mode Label:** `HISTORICAL_REPLAY_NOT_LIVE` (no live market-data feed, no broker integration, no real orders)  
**Artifact:** [shadow_replay_reliance.csv](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase33_vol_risk/shadow_replay_reliance.csv) (`233` sequential sessions on `RELIANCE.NS`)

## Recorded Schema
- `Date`: Prediction session timestamp (`T`)
- `mode`: Explicitly tagged `HISTORICAL_REPLAY_NOT_LIVE`
- `model_version`: `ridge_f_g_5d_exp` (fit strictly on rows where `mat_date_5 < eval_start`)
- `hist_rv20_forecast`: Baseline 20-day rolling realized volatility at day `T`
- `ridge_5d_forecast`: Experimental Ridge (`F_G_vol_focused`) 5-session forecast
- `realized_5d_rv`: Subsequent realized 5-session volatility (blank when not yet matured)
- `hyp_risk_mult`: Conservative multiplier clipped to `[0.40, 1.00]`
- `hyp_stop_mult`: `2.5` if `ridge_5d_forecast > 1.15 × train_median`, else `2.0`

## Transition to True Prospective Paper Trading
Once a live end-of-day NSE feed is connected in a future phase, append one immutable JSON/CSV line per session after market close using frozen `ridge_f_g_5d_exp` weights, and backfill `realized_5d_rv` only after `T+5` closes. Never alter production `config/risk_config.yaml` automatically.
