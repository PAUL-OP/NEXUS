# Phase 27 — Dumroo Hackathon Readiness Report

## 1. Requirement Completion Checklist

| Hackathon Requirement | Status | Evidence |
|---|---|---|
| Five factors & justification | **Complete** | `src/features/`, [final_backtest_report.md](file:///c:/Users/Acer/Desktop/Nexus/docs/final_backtest_report.md) (custom factor: `Volume-Pressure Imbalance`) |
| Decision engine (`BUY`/`SELL`/`HOLD`) | **Complete** | [decision_engine.py](file:///c:/Users/Acer/Desktop/Nexus/src/intelligence/decision_engine.py) |
| Reason for every trading decision | **Complete** | Full reasoning string logged in `decisions_log` & shown in Tabs 1, 3, 7 |
| Entry & exit strategy | **Complete** | Next-open execution, `2.0× ATR` trailing stop, `7`-session max hold, `ml_sell` |
| Position sizing | **Complete** | `floor(risk_budget / stop_distance)` bounded by cash & `95%` exposure |
| Profit target (daily/weekly/monthly) | **Complete** | `1.0%` monthly **evaluation target** (reporting only; never forces trades) |
| Max loss per trade | **Complete** | `0.5%` planned risk budget (`config/risk_config.yaml`) |
| Overall max loss | **Complete** | `1.5%` daily loss lock + `8.0%` max drawdown lock |
| Backtest >= 2 years daily data | **Complete** | `5.07` years (`2021-11-29` to `2026-12-24`, `1,255` sessions) |
| Trading costs | **Complete** | Full NSE equity delivery schedule + `5 bps`/side slippage (`~0.37%` RT) |
| Unseen-data policy | **Documented (with caveat)** | `2024–2025` & `2026` explicitly labeled as previously examined/used; untouched evidence staged via Phase 26 paper trading |
| Working code & setup instructions | **Complete** | [README.md](file:///c:/Users/Acer/Desktop/Nexus/README.md), [requirements.txt](file:///c:/Users/Acer/Desktop/Nexus/requirements.txt) |
| Consolidated backtest report | **Complete** | [final_backtest_report.md](file:///c:/Users/Acer/Desktop/Nexus/docs/final_backtest_report.md) |
| Short demo script | **Complete** | [demo_script.md](file:///c:/Users/Acer/Desktop/Nexus/docs/demo_script.md) |
| One-page design & AI log | **Complete** | [hackathon_design_and_ai_log.md](file:///c:/Users/Acer/Desktop/Nexus/docs/hackathon_design_and_ai_log.md) |

## 2. Verification Results
- **Automated Tests (`pytest tests/ -v`):** **28 / 28 passed** (`19.44s`).
- **Streamlit Dashboard (`AppTest` on `app.py`):** **Passed** (`9` tabs, zero exceptions).
- **Production Integrity:** Production configs (`config/settings.yaml`, `config/risk_config.yaml`, `config/model_config.yaml`) and `v1_base` checkpoints remain untouched. No live broker integration or credentials exist in the repo.
- **Secrets & Repo Hygiene:** `.gitignore` excludes `data/raw/`, `data/cache/`, `data/paper_trading_v2/`, `.env`, `*.key`, venvs, and caches.

## 3. Files Created / Modified in Phase 27
- [dashboard/overview.py](file:///c:/Users/Acer/Desktop/Nexus/dashboard/overview.py) — Added Production vs. Experimental clarity, probability/uncertainty summary, risk limits strip, and latest decision reasoning.
- [docs/final_backtest_report.md](file:///c:/Users/Acer/Desktop/Nexus/docs/final_backtest_report.md)
- [docs/hackathon_design_and_ai_log.md](file:///c:/Users/Acer/Desktop/Nexus/docs/hackathon_design_and_ai_log.md)
- [docs/demo_script.md](file:///c:/Users/Acer/Desktop/Nexus/docs/demo_script.md)
- [docs/hackathon_readiness_report.md](file:///c:/Users/Acer/Desktop/Nexus/docs/hackathon_readiness_report.md)

## 4. Remaining Limitations (Non-Blocking for Submission)
- No demonstrated directional alpha across the 5-stock 2024–2025 basket (`Spearman ρ = -0.0006`); disclosed honestly in all reports.
- `data/paper_trading_v2/decisions.jsonl` awaits genuinely new post-2026 daily sessions.

## 5. Final Demo Launch Command
```powershell
streamlit run app.py
```
