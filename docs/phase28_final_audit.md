# Phase 28 — Final Audit & Demo Failure Simulation Report

## 1. Profit Target & Risk Limit Audit
From [risk_config.yaml](file:///c:/Users/Acer/Desktop/Nexus/config/risk_config.yaml):
- **Monthly Profit Target:** `1.0%` (`monthly_profit_target_pct: 0.01`) — strictly a reporting/evaluation target; never forces trades.
- **Maximum Planned Loss per Trade:** `0.5%` of equity (`risk_per_trade_pct: 0.005`).
- **Daily Loss Lock:** `1.5%` of start-of-day equity (`daily_loss_limit_pct: 0.015`).
- **Overall Maximum Drawdown Lock:** `8.0%` from peak equity (`max_drawdown_limit_pct: 0.08`).
- **Historical Achievement:** In the `2026` diagnostic run (`+0.50%` net over `~11.5` months), the `1.0%` monthly evaluation target was **not** achieved on average; in `2024–2025` (5-stock basket), net returns were negative (`-1.50%` at `2.0× ATR`). This is honestly disclosed in all reports.

## 2. Demo Failure Simulation Results
| Failure Scenario | Observed Behavior | Status |
|---|---|---|
| Missing model checkpoint (`load_model_version('does_not_exist')`) | Raises explicit `FileNotFoundError` | **PASS** |
| Empty market DataFrame (`run_backtest(pd.DataFrame())`) | Raises explicit `ValueError: Cannot run backtest on empty DataFrame.` | **PASS** |
| Invalid / stale market data (`BAD.NS`, `360d` old, price `0.0`) | Returns `data_status=INVALID`, `final_action=HOLD`, `rejection_reason='STALE_DATA (360d old); INVALID_PRICE_OR_ATR'` | **PASS** |
| Missing `data/paper_trading_v2/decisions.jsonl` | Dashboard Tab 9 displays clear info message without crashing | **PASS** |
| Network / Yahoo Finance outage | Tabs 1–9 run 100% offline from committed `data/processed/`, `data/reports/`, and `models/` | **PASS** |

## 3. Final Submission Audit
- **All required deliverables exist:** Code, 28 passing tests, 9-tab Streamlit app, [final_backtest_report.md](file:///c:/Users/Acer/Desktop/Nexus/docs/final_backtest_report.md), [hackathon_design_and_ai_log.md](file:///c:/Users/Acer/Desktop/Nexus/docs/hackathon_design_and_ai_log.md), [demo_script.md](file:///c:/Users/Acer/Desktop/Nexus/docs/demo_script.md), [hackathon_readiness_report.md](file:///c:/Users/Acer/Desktop/Nexus/docs/hackathon_readiness_report.md), and Phase 28 docs.
- **Production vs. Experimental separation:** Clearly labeled in dashboard (`Tabs 1–7` vs `Tabs 8–9`) and enforced in config (`use_regime_for_sizing: false`).
- **No credentials, raw dumps, or caches tracked:** Verified via `.gitignore` and fresh clone inspection.
- **Production configs & checkpoints untouched:** Verified against Phase 25 SHA-256 hashes.
- **Remaining Blockers:** None for hackathon submission/demo.
