# Phase 29 — NEXUS Trade Intelligence Terminal Product Guide

## Overview
NEXUS Trade is an 11-tab dark-theme quantitative decision-support terminal (historical simulation only; no live broker integration).

## Tabs Guide

| Tab | Mode | Purpose |
|---|---|---|
| 1. **Overview** | Production (`v1_base`) | Latest `RELIANCE.NS` close, EMAs, signal, probabilities, uncertainty, risk limits, and reasoning |
| 2. **Five Factors** | Production | Five normalized `[-1, +1]` market indicators (`Trend`, `Momentum`, `Volatility`, `Volume-Pressure Imbalance`, `Market Regime`) |
| 3. **AI Decision & Uncertainty** | Production | Calibrated `BUY/HOLD/SELL` probabilities, disagreement, normalized entropy, adaptive threshold |
| 4. **Adaptive Intelligence** | Production | Threshold history across regime + 30-trade performance adaptation |
| 5. **Risk Management** | Production | Cash, exposure, `0.5%` risk budget, `2× ATR` trailing stop, `1.5%` daily & `8%` drawdown locks |
| 6. **Backtest & Ablation** | Production | Equity curves, drawdown, benchmark comparison, factor-removal ablation, trade log |
| 7. **Explainability** | Production | Causal historical decision replay with separate retrospective outcome expander |
| 8. **Stock Terminal** | Historical / Offline | 5-stock selector (`RELIANCE`, `HDFCBANK`, `INFY`, `TCS`, `ICICIBANK`) with candlestick, volume, source badge, and honest unavailability notice for non-`RELIANCE` production logs |
| 9. **Trade Simulator** | Calculator Only | Interactive hypothetical trade planner enforcing `<= 0.50%` risk budget, ATR stop, and full NSE delivery costs |
| 10. **v2 Risk Intelligence** | Experimental | Phase 24/25 regime probabilities, 80% quantile intervals, and A/B/C/D comparison |
| 11. **v2 Prospective Paper Trading** | Experimental | Frozen Phase 26 paper-trading status, config hash, and JSONL decision log |

## Launch Command
```powershell
streamlit run app.py
```
