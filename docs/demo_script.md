# NEXUS Trade — 4–5 Minute Hackathon Demo Script (11-Tab App)

## Sequence

1. **Overview (`0:00 – 0:40`) — Tab 1**
   - Launch `streamlit run app.py`.
   - Highlight the problem (fixed thresholds break across shifting NSE regimes), frozen `v1_base` config, data freshness / checkpoint status, and hard risk limits (`0.50%`/trade, `1.5%` daily lock, `8.0%` max DD lock).
2. **Five Factors (`0:40 – 1:25`) — Tab 2**
   - Walk through the five normalized `[-1, +1]` scores (`Trend Strength`, `Momentum`, `Volatility`, custom `Volume-Pressure Imbalance`, `Market Regime` using NIFTY 50 & India VIX with realized-volatility fallback).
3. **AI Decision & Uncertainty (`1:25 – 2:00`) — Tab 3**
   - Show the reusable decision explanation card: calibrated `BUY/HOLD/SELL` probabilities, ensemble disagreement vs limit, normalized entropy vs limit, adaptive threshold, risk-gate status, and exact rejection reasons.
4. **Adaptive Intelligence & Risk Management (`2:00 – 2:40`) — Tabs 4 & 5**
   - Show one-way conservative adaptation and hard non-bypassable risk limits (`0.50%` risk/trade, `2× ATR` trailing stop, `1.5%` daily lock, `8.0%` max DD lock).
5. **Backtest & Model Performance (`2:40 – 3:15`) — Tab 6**
   - Point out the explicit separation between **Prediction Metrics** (log loss, Brier score, calibration method, decision distribution, disagreement) and **Trading Profitability** (net P&L, benchmarks, drawdown, sample size).
   - Disclose honestly: `2026` `RELIANCE.NS` (`+0.50%`, `0.81%` MaxDD vs Buy & Hold `-20.59%`) was previously examined for diagnostics/tuning; `2024–2025` 5-stock validation showed negative net returns across all 5 stocks after NSE delivery costs.
6. **Historical Signal Replay (`3:15 – 3:45`) — Tab 7 (`Explainability`)**
   - Select a recorded session (`2026-01-05` to `2026-12-16`) to show day-`T` OHLCV, factors, probabilities, and rejection reasons — then open the separate **Retrospective Outcome** expander (proving zero look-ahead).
7. **Stock Terminal & Trade Simulator (`3:45 – 4:30`) — Tabs 8 & 9**
   - In **Stock Terminal**, inspect `RELIANCE.NS` (`PROCESSED HISTORICAL (Offline)`), then switch to `HDFCBANK.NS` (`CACHED` / `UNAVAILABLE`, no fabricated decisions).
   - In **Trade Simulator**, show Breakeven exit after costs, Risk/Reward ratio, Capital Deployed, Planned Stop-Loss Risk, the 3-scenario table (Stop-Loss / Breakeven / Target), and the overnight gap-risk warning.
8. **v2 Experimental Tabs (`4:30 – 4:50`) — Tabs 10 & 11**
   - Briefly show `v2 Risk Intelligence (Experimental)` and `v2 Prospective Paper Trading` — strictly isolated from production (`use_regime_for_sizing: false`).

## Fallback Plan
- All processed data (`data/processed/`), reports (`data/reports/`), and frozen models (`models/`) run **100% offline**.
- If Streamlit cannot launch, run `pytest tests/ -v` and walk through [phase31_validation_report.md](file:///c:/Users/Acer/Desktop/Nexus/docs/phase31_validation_report.md) and [final_backtest_report.md](file:///c:/Users/Acer/Desktop/Nexus/docs/final_backtest_report.md).
