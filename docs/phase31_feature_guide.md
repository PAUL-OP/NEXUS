# Phase 31 — Feature Guide

**Scope:** Explainability, Trade Outcome Analysis, Historical Signal Replay, Model Performance Clarity, and Data Reliability across the existing **11-tab** Streamlit application. No new ML models, no config changes, no live broker integration.

---

## 1. Reusable Decision Explainability (`dashboard/decision_card.py`)
- Shared by **Tab 3 (`AI Decision & Uncertainty`)** and **Tab 7 (`Explainability`)**.
- Derives every status strictly from actual recorded outputs (`prob_buy`, `prob_hold`, `prob_sell`, `disagreement`, `entropy`, `adaptive_threshold`, `risk_status`, `action`, `reasoning`) and `config/model_config.yaml` limits.
- Displays:
  - Final decision (`BUY`/`HOLD`/`SELL`) and top predicted class
  - Adaptive threshold pass/reject status
  - Ensemble disagreement vs limit
  - Normalized entropy vs limit
  - Risk-gate status (`OPEN` vs `LOCKED`)
  - Explicit trade rejection / `HOLD` reasons
  - Five-factor indicator table (clearly labeled as day-`T` close indicators, not causal SHAP attributions)

## 2. Enhanced Trade Outcome Analysis (`src/utils/trade_simulator.py`, `dashboard/trade_simulator_ui.py`)
- Reuses production `calculate_position_size`, `compute_initial_stop`, and `compute_nse_delivery_cost`.
- New outputs:
  - **Capital Deployed (incl. Entry Cost)**
  - **Planned Stop-Loss Risk (₹)**
  - **Breakeven Exit Price (after costs)** computed via bisection against exact NSE delivery charges + slippage
  - **Risk / Reward Ratio** (`(target - entry) / (entry - stop)`)
  - **3-Scenario Comparison Table:** `Stop-Loss`, `Breakeven (after costs)`, and `Target Exit` with Gross PnL, Round-Trip Costs, and Net PnL
  - **Overnight Gap-Risk Warning** noting stop-loss assumes execution at the stop price
- Invariants preserved: risk slider hard-capped at `0.50%`, unslipped entry/exit prices so slippage is counted **once**, explicit simulation-only disclaimer.

## 3. Historical Signal Replay (`dashboard/explainability.py`)
- Uses **recorded** production decisions (`data/reports/nexus_decisions.csv`: 233 sessions, `2026-01-05` to `2026-12-16`).
- Displays day-`T` OHLCV, recorded equity, and full decision explanation card without regenerating predictions.
- Post-decision outcomes (`T+1` open → `T+6` open) and any matching next-session simulated trade from `data/reports/nexus_trades.csv` remain isolated inside a collapsed **Retrospective Outcome** expander.

## 4. Model Performance vs Trading Profitability (`dashboard/backtest.py`)
- **Prediction Metrics** section shows calibration method, validation log loss, validation Brier score, balanced accuracy reference, decision distribution (`BUY`/`HOLD`/`SELL` counts), and mean/max ensemble disagreement.
- **Trading Profitability & Risk Metrics** section separately displays equity curves, drawdown, benchmarks, factor-removal ablation, evaluation dates, trade sample size, and an honest disclosure that `2026` was previously examined and `2024–2025` 5-stock validation was negative across all 5 stocks.

## 5. Data Reliability (`src/utils/data_status.py`, `dashboard/overview.py`, `dashboard/stock_terminal.py`)
- Reports exact dataset availability, latest date, row count, missing OHLCV cell count, and staleness warning (`> 10` calendar days).
- Checks that the latest registered model metadata points to an existing checkpoint file on disk.
- Fixes stale tab reference in `dashboard/overview.py` (`Tabs 8–9` → `Tabs 10–11`).
