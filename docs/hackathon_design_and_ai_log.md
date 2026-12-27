# NEXUS Trade — One-Page Design Document & AI Usage Log

## Problem Statement
Fixed-threshold indicator trading strategies degrade when market regimes shift between trending, sideways, and volatile conditions. **NEXUS Trade** is a simulation-only, five-factor ML trading decision system for Indian NSE daily equities (`RELIANCE.NS`, benchmarked on a 5-stock basket) emphasizing **strict causality, uncertainty awareness, dynamic risk control, and honest validation**.

## Architecture & Five-Factor Rationale
`Data (yfinance + VIX RV fallback) → Five Causal Factors [-1, +1] → 3-Member XGBoost Ensemble → Calibration & Uncertainty Gates → Dual Adaptation (Regime + 30-Trade Performance) → Risk Engine (ATR Stops, Daily/DD Locks) → Event-Driven Backtester (Next-Open + NSE Costs) → 9-Tab Streamlit Terminal`.

1. **Trend Strength** (`EMA 20/50/200`) — trend direction/alignment.
2. **Momentum** (`RSI 14`, `ROC 5/10`) — movement speed.
3. **Volatility** (`ATR%`, `RV 20`) — signed risk intensity (`1 - 2×pct`).
4. **Volume-Pressure Imbalance *(Custom Factor)*** (`RelVol`, `CLV`, `OBV momentum`) — checks whether volume supports observed price moves without claiming participant identity.
5. **Market Regime** (NIFTY 50 trend + India VIX / 20d RV fallback) — 4-state market context.

## Decision Engine, Risk Management & Deliberate Exclusions
- **BUY / SELL / HOLD:** `HOLD` is a first-class decision triggered by confidence, disagreement (`<= 0.12`), entropy (`<= 0.980`), or risk locks.
- **Risk Limits (`config/risk_config.yaml`):** `₹1,00,000` capital, `0.5%` planned risk/trade, `2.0× ATR` trailing stop (production; `2.5×` validated experimentally), `7`-session max hold, `1.5%` daily loss lock, `8.0%` max drawdown lock, `1.0%` monthly evaluation target (reporting only, never forces trades).
- **Deliberately Excluded:** Live broker execution, options/futures, short selling/leverage, intraday data, news/social sentiment, deep RL, and unvalidated regime-based v2 sizing (`use_regime_for_sizing: false`).

## Limitations
- Short-horizon (`5`-session) single-stock technical features show **no statistically significant directional alpha** after `0.37%` RT NSE delivery costs (`ρ = -0.0006` across 5 stocks in 2024–2025).
- Gap-down opens can exceed the planned `0.5%` stop budget (e.g., `HDFCBANK.NS` worst loss `-0.882%` at `2.0× ATR`).

## AI Usage Log (Actual Project History — Key Decisions)
| Phase | AI Suggestion / Finding | How Verified | Action Taken |
|---|---|---|---|
| Phase 3 | Concat 5 factor DataFrames into `df` | `pytest` failed with duplicate `vix_is_fallback` column | **Modified** — removed duplicate in `market_regime.py` |
| Phase 5 | Early stopping (`30` rounds) + sigmoid calibration | Stopped at `[0, 6, 7]` trees; sigmoid collapsed `P_buy` to `[0.402, 0.405]` | **Rejected / Modified** — fixed `n_estimators=80, max_depth=3`, isotonic |
| Phase 6 | Initial thresholds `0.55` / entropy `0.70` | Produced `0` trades (`entropy ~0.90–0.98`) | **Modified** — tuned on validation only (`0.40` / `0.980`) |
| Phase 9 | `excess.std() > 0` guard in Sharpe | Zero-trade runs emitted `-3.4e16` Sharpe | **Modified** — added `> 1e-10` guard |
| Phase 16 | Monthly retrain `dt - 10 calendar days` | Audit caught **136 / 492** holiday/weekend leakage violations | **Fixed** — explicit `label_maturity_date < dt` + internal purge |
| Phase 20 | Phase 19 `₹371.57` gross-minus-cost gap | Reconciled cash-flow `net_pnl` against slipped `gross_pnl` | **Documented** — slippage double-counted in display subtraction only (`₹0.01` match) |
| Phase 25 | Phase 24 regime classifier for sizing | Benchmarked vs persistence baseline: lost `0 / 5` stocks | **Rejected for sizing** — set `use_regime_for_sizing: false` |
