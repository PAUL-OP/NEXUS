# NEXUS Trade — Adaptive Five-Factor Trading Intelligence

An adaptive, five-factor machine learning trading decision system for Indian NSE daily equities (`RELIANCE.NS`), combining **XGBoost ensemble prediction**, **uncertainty estimation**, **market-regime adaptation**, **performance-based adaptation**, **dynamic ATR risk management**, and an **event-driven backtester** with a **Streamlit + Plotly** quantitative terminal.

> **Simulation Only:** This system is strictly for historical simulation and research. It does not place live orders or connect to any broker.

---

## Setup & Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the Pipeline & Tests

```bash
# 1. Run all automated unit & integration tests (20 tests)
pytest tests/ -v

# 2. Run benchmarks, ablation studies (A–E), and unseen test evaluation
python -m src.backtesting.experiments

# 3. Launch the interactive quantitative terminal
streamlit run app.py
```

## Project Structure

- `config/` — `settings.yaml`, `risk_config.yaml`, `model_config.yaml`
- `src/data/` — `yfinance` ingestion, OHLCV validation, preprocessing & VIX fallback
- `src/features/` — Five normalized factors (`[-1, +1]`): Trend, Momentum, Volatility, Volume-Pressure Imbalance, Market Regime
- `src/labels/` — 5-session forward open-to-open net return labels & purged chronological splitting
- `src/models/` — Weighted baseline, 3-member XGBoost ensemble, isotonic/sigmoid calibration, versioned model registry
- `src/intelligence/` — Uncertainty gating, regime adaptation, performance adaptation, central decision engine
- `src/risk/` — ATR position sizing, monotonic trailing stop-loss, daily loss (1.5%) & max drawdown (8%) monitor
- `src/backtesting/` — Event-driven simulator, NSE equity delivery cost schedule, metrics, experiment runner
- `dashboard/` & `app.py` — 7-tab dark-theme quantitative terminal
- `tests/` — 8 automated test suites (`test_data.py` .. `test_backtesting.py`)
- `docs/` — `methodology.md`, `limitations.md`, `backtest_report.md`, `ai_usage_log.md`
