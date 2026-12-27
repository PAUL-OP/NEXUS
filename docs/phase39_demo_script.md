# Phase 39 — Final Live Demo Script (4 Minutes)

1. **`Overview` (`0:00 – 0:50`)** — Tagline `"Smarter Trading. Lower Risk."`, offline status badge, `RELIANCE.NS` candlestick/volume, `AI Decision` banner + `"Why this decision?"`. Switch stock dropdown once (`HDFCBANK.NS`) to show `Research (Non-Prod)` badge vs `Production` badge.
2. **`Stock Terminal` → `Five Factors` (`0:50 – 1:25`)** — Show causal day-`T` normalized `[-1, +1]` factors (`Trend`, `Momentum`, `Volatility`, custom `Volume-Pressure Imbalance`, `Market Regime`).
3. **`Trade Simulator` (`1:25 – 2:05`)** — Change Exit Price `1300 → 1400`; highlight `0.50%` hard risk cap, Breakeven Exit after costs, Risk/Reward ratio, 3-scenario table, single-counted slippage, and overnight gap-risk warning.
4. **`Backtesting` (`2:05 – 2:45`)** — Point out Prediction Metrics separated from Trading Profitability, plus honest disclosures (`2026` previously examined; `2024–2025` 5-stock basket negative net of NSE delivery costs).
5. **`Historical Replay` + XAI (`2:45 – 3:30`)** — Select a recorded session (`233` total), open collapsed **Retrospective Outcome** (proving zero look-ahead), then show **Unified XAI Audit (SHAP vs LIME)** with raw-output disclaimer and stability metrics.
6. **`Risk Analytics`, `Settings`, `About` (`3:30 – 4:00`)** — Hard locks (`0.50% / 1.50% / 8.00%`), isolated `v2` experimental views, verified checkpoint status. Close on `Overview`.

**Offline Fallback:** Runs 100% locally with zero internet required. Backup: `pytest tests/ -q` (`41 passed`).
