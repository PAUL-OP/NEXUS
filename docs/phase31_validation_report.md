# Phase 31 — Validation Report

**Status:** Complete (all automated tests and 11-tab AppTest passed; production configs and model checkpoints unchanged)  
**Date:** 2026-12-27  
**Repository:** https://github.com/PAUL-OP/NEXUS  
**Scope:** Explainability, trade outcome analysis, historical signal replay, model performance clarity, and data reliability — no new ML models, no strategy changes, no live broker integration.

---

## 1. Automated Verification Summary
Command: `pytest tests/ -v` + Streamlit `AppTest` against `app.py`.

- **Pytest Suite:** **`36 / 36 passed`** in `20.40s` (Python `3.11.9`, `pytest 9.2.0`).
  - New tests in [test_phase31_enhancements.py](file:///c:/Users/Acer/Desktop/Nexus/tests/test_phase31_enhancements.py):
    - `test_evaluate_decision_gates_rejects_and_accepts` — PASSED
    - `test_simulator_breakeven_rr_and_scenarios` — PASSED
    - `test_data_freshness_and_checkpoint_checks` — PASSED
- **Streamlit AppTest:** **PASSED** — `11` tabs rendered with zero exceptions.

## 2. Priority-by-Priority Audit

| Priority | Deliverable | Result | Notes |
| --- | --- | --- | --- |
| 1. Decision Explainability | [decision_card.py](file:///c:/Users/Acer/Desktop/Nexus/dashboard/decision_card.py) | **COMPLETE** | Reused in Tab 3 (`predictions.py`) and Tab 7 (`explainability.py`). Every gate status and rejection reason derives from actual recorded outputs and `config/model_config.yaml` limits. |
| 2. Trade Outcome Analysis | [trade_simulator.py](file:///c:/Users/Acer/Desktop/Nexus/src/utils/trade_simulator.py), [trade_simulator_ui.py](file:///c:/Users/Acer/Desktop/Nexus/dashboard/trade_simulator_ui.py) | **COMPLETE** | Added Risk/Reward ratio, exact breakeven exit after costs, capital deployed, planned stop-loss risk, 3-scenario table (`Stop-Loss`, `Breakeven (after costs)`, `Target Exit`), and overnight gap-risk warning. Costs & slippage deducted once; risk capped at `0.50%`. |
| 3. Historical Signal Replay | [explainability.py](file:///c:/Users/Acer/Desktop/Nexus/dashboard/explainability.py) | **COMPLETE** | Uses 233 recorded sessions from `data/reports/nexus_decisions.csv` (`2026-01-05` to `2026-12-16`). Day-`T` OHLCV and explanation stay separate from the collapsed post-decision retrospective expander (including matching `T+1` trades from `nexus_trades.csv`). |
| 4. Model Performance Dashboard | [backtest.py](file:///c:/Users/Acer/Desktop/Nexus/dashboard/backtest.py) | **COMPLETE** | Separates **Prediction Metrics** (calibration method, log loss, Brier score, decision distribution, disagreement) from **Trading Profitability** (net P&L, benchmarks, drawdown, sample size, evaluation period). Discloses `2026` was previously examined and `2024–2025` 5-stock results were negative. |
| 5. Data Reliability | [data_status.py](file:///c:/Users/Acer/Desktop/Nexus/src/utils/data_status.py), [overview.py](file:///c:/Users/Acer/Desktop/Nexus/dashboard/overview.py), [stock_terminal.py](file:///c:/Users/Acer/Desktop/Nexus/dashboard/stock_terminal.py) | **COMPLETE** | Reports availability, latest date, row count, missing OHLCV count, staleness warnings, and checkpoint file existence. Never fabricates missing data or decisions. |
| 6. Product Polish | [app.py](file:///c:/Users/Acer/Desktop/Nexus/app.py), [overview.py](file:///c:/Users/Acer/Desktop/Nexus/dashboard/overview.py), [demo_script.md](file:///c:/Users/Acer/Desktop/Nexus/docs/demo_script.md) | **COMPLETE** | All 11 tabs preserved; fixed stale `Tabs 8–9` notice in Overview to `Tabs 10–11`; updated demo script to match 11-tab layout. |

## 3. Honest Limitations & Deferred Items
- **Confusion matrix / per-class validation balanced accuracy:** Not stored in `models/metadata/*.json`, so Tab 6 displays `See Phase 14/22 Docs` instead of inventing numbers or retraining a model.
- **Fresh-clone test:** Full fresh-clone verification was performed in Phase 28 (prior to Phase 29/31 UI additions). Phase 31 verified all 36 tests and 11-tab AppTest in the active workspace.
- **Non-fatal Streamlit warnings:** `use_container_width` emits deprecation warnings (suggesting `width='stretch'`); left unchanged outside scope to keep diffs minimal.
- **Research Honesty:** Neither `2024–2025` nor `2026` is untouched out-of-sample data; no profitability claim is made.

## 4. Strict Restrictions Check
- Production model checkpoints (`models/`): **Unchanged**
- Production configs (`config/settings.yaml`, `config/risk_config.yaml`, `config/model_config.yaml`): **Unchanged**
- Live broker integration: **None**
- Historical reports (`data/reports/*`): **Preserved**
