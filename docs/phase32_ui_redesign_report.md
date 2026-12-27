# Phase 32 — Minimal Demo-First UI Redesign Report

**Status:** Complete (all 9 sidebar pages and 36/36 pytest tests verified; production configs and model checkpoints unchanged)  
**Date:** 2026-12-27  
**Repository:** https://github.com/PAUL-OP/NEXUS  
**Scope:** Frontend visual redesign & sidebar navigation matching the deep-navy minimal mockup — no new ML models, no strategy changes, no fabricated prices or predictions.

---

## 1. Visual Theme & Branding
- [.streamlit/config.toml](file:///c:/Users/Acer/Desktop/Nexus/.streamlit/config.toml): Updated to deep navy (`#070D1B`), secondary panel (`#0F172B`), electric blue primary (`#2563EB`), crisp light text (`#E6EDF7`).
- [dashboard/theme.py](file:///c:/Users/Acer/Desktop/Nexus/dashboard/theme.py): Centralized CSS applying subtle glass borders, rounded card containers, compact metric typography, green (`#10B981`) / red (`#EF4444`) / amber (`#F59E0B`) / purple (`#8B5CF6`) semantic accents, and pill badges.

## 2. Minimal Demo-First Overview (`dashboard/overview_minimal.py`)
Rebuilt strictly from real NEXUS outputs (no mockup numbers copied):
- **Header:** `"Smarter Trading. Lower Risk."` tagline, subtitle, offline data source badge, and latest session timestamp.
- **Main Row — Left (`Stock Analysis`):** 5-stock NSE selector, actual latest close & daily `%` move, honest availability badge (`PROCESSED` / `CACHED` / `UNAVAILABLE`), timeframe selector (`1M`, `3M`, `6M`, `1Y`), combined Plotly candlestick + volume subplot.
- **Main Row — Right (`AI Decision`):** Large `BUY` / `SELL` / `HOLD` banner (or honest `UNAVAILABLE` for non-`RELIANCE.NS` stocks), `BUY`/`SELL`/`HOLD` probabilities, confidence, entropy, risk-gate status, decision date, and expandable `"Why this decision?"` reusing `render_decision_explanation(...)`.
- **Bottom Row (3 Compact Action Cards):**
  1. **Trade Simulator** — short description + `Open Simulator →` navigation button.
  2. **Backtest Summary** — real evaluation period, `Full NEXUS` net return & win rate from `data/reports/experiment_results.json` + `View Details →` button.
  3. **Historical Replay** — count of recorded sessions + `Open Replay →` button.

## 3. Sidebar Navigation (9 Dedicated Pages in `app.py`)
All existing backend and experimental views remain accessible without crowding the Overview:

| Sidebar Page | View(s) Rendered |
| --- | --- |
| `Overview` | Minimal demo-first layout (`overview_minimal.py`) |
| `Stock Terminal` | Sub-tabs: `Stock Terminal`, `Five Factors` |
| `Trade Simulator` | Enhanced simulator with breakeven, R/R, 3 scenarios, gap-risk warning |
| `Backtesting` | Equity curves, drawdown, benchmarks, factor ablation, trade log |
| `Model Performance` | Sub-tabs: `AI Decision & Uncertainty`, `Adaptive Intelligence` |
| `Risk Analytics` | Sub-tabs: `Production Risk`, `v2 Risk Intelligence (Experimental)`, `v2 Prospective Paper Trading` |
| `Historical Replay` | 233 recorded sessions + isolated retrospective outcome expander |
| `Settings` | Read-only frozen config, data freshness, checkpoint integrity (`info_pages.py`) |
| `About` | 5 factors, hard risk guardrails, research honesty disclaimer (`info_pages.py`) |

## 4. Verification Results
- **Pytest:** **`36 / 36 passed`** in `7.04s`.
- **Streamlit AppTest:** All **9 sidebar pages** rendered with zero exceptions; switching `Overview` stock selector between `RELIANCE.NS` and `HDFCBANK.NS` passed with zero exceptions.
  - Verified output: `OK: Overview`, `OK: Stock Terminal`, `OK: Trade Simulator`, `OK: Backtesting`, `OK: Model Performance`, `OK: Risk Analytics`, `OK: Historical Replay`, `OK: Settings`, `OK: About`.

## 5. Honest Notes
- **Screenshots:** Automated headless browser screenshots are not attached in this report because the Streamlit server runs inside the local environment; launch `streamlit run app.py` to capture live demo screenshots from your browser.
- **Non-fatal Streamlit warnings:** Legacy tabs (`factors.py`, `backtest.py`, `explainability.py`, etc.) still emit `use_container_width` deprecation warnings; the new `overview_minimal.py` uses `width="stretch"`.
- **Production Integrity:** `models/`, `config/*.yaml`, and `data/reports/*` remain untouched.
