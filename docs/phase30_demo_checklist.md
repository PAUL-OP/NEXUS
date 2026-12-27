# Phase 30 — Pre-Demo Checklist & Live Walkthrough

**Project:** NEXUS Trade — Adaptive Five-Factor Trading Intelligence  
**Launch Command:** `streamlit run app.py`  
**Mode:** Historical simulation & hypothetical calculations only (no live broker integration, no real orders)

## 1. Pre-Demo Verification (5 Minutes Before)
- [ ] Confirm repo is on `main` and clean (`git status`).
- [ ] Verify offline processed files exist:
  - `data/processed/features.csv`
  - `data/reports/nexus_decisions.csv`
  - `data/reports/nexus_equity_curve.csv`
  - `data/reports/nexus_trades.csv`
  - `data/reports/benchmark_equity_curves.csv`
  - `data/reports/experiment_results.json`
- [ ] Verify cached basket data (optional for non-RELIANCE candlesticks): `data/cache/phase21/{hdfcbank,infy,tcs,icicibank}_raw.csv`.
  - If absent, Stock Terminal cleanly shows `UNAVAILABLE (No local dataset)` with no fabricated data.
- [ ] Launch app locally: `streamlit run app.py`.
- [ ] Confirm all **11 tabs** load without exceptions:
  1. `Overview`
  2. `Five Factors`
  3. `AI Decision & Uncertainty`
  4. `Adaptive Intelligence`
  5. `Risk Management`
  6. `Backtest & Ablation`
  7. `Explainability`
  8. `Stock Terminal`
  9. `Trade Simulator`
  10. `v2 Risk Intelligence (Experimental)`
  11. `v2 Prospective Paper Trading`

## 2. Live Demo Flow (3–5 Minutes)
1. **Overview** — Frame problem (fixed thresholds vs adaptive ML), point out offline historical simulation disclaimer, frozen `v1_base` config, and risk guardrails (0.50% max risk/trade, 1.5% daily loss lock, 8.0% max drawdown lock).
2. **Stock Terminal** — Select `RELIANCE.NS`: show `PROCESSED HISTORICAL (Offline)` badge, 120-session candlestick & volume charts, five-factor indicator readings, and latest production decision log. Switch to `HDFCBANK.NS` (or any other basket stock) to show `CACHED HISTORICAL` / `UNAVAILABLE` badge and honest message that `v1_base` decisions are precomputed for `RELIANCE.NS` only.
3. **Trade Simulator** — Keep default inputs (`₹100,000` capital, `₹1,300` entry, `₹25` ATR, `2.0×` stop, `0.50%` risk). Walk through:
   - Breakeven (`₹1,300` exit): Gross PnL `₹0.00`, Net PnL negative by exact round-trip NSE delivery costs + slippage.
   - Profitable (`₹1,400` exit): Gross PnL `+₹1,000.00`, Net PnL reduced once by round-trip costs.
   - Stop-loss (`₹1,250` exit): Gross PnL `-₹500.00`, Net PnL worse by round-trip costs (note overnight gap risk is excluded from planned stop-loss floor).
4. **Backtest & Ablation** — Show corrected `2026` `RELIANCE.NS` comparison (explicitly state `2026` was previously examined for diagnostics/tuning, not untouched OOS) and emphasize honest limitations (negative net expectancy across `2024–2025` 5-stock basket; no profitability claim).
5. **v2 Tabs (Experimental)** — Briefly note `v2 Risk Intelligence` and `v2 Prospective Paper Trading` are strictly isolated from production `v1_base`.

## 3. Key Reminders for Q&A / Judging
- **No fabricated data or live claims:** Every price/decision is historical (`PROCESSED` / `CACHED`) or clearly labeled `UNAVAILABLE`.
- **No profitability claims:** Production `RELIANCE.NS` `2026` result is `+0.50%` (`13` trades, small sample, previously examined); `2024–2025` 5-stock basket showed negative net returns across all 5 stocks.
- **No double-counting in Trade Simulator:** Unslipped entry/exit prices; `total_cost_with_slippage` counts NSE delivery charges + slippage exactly once.
- **Hard limits enforced:** Risk budget slider is capped at `0.50%`; simulator function also rejects `risk_pct > 0.50%`.

## 4. Fallback Plan
- If browser/network fails: run completely offline using local `data/processed/` and `data/reports/`.
- If Streamlit fails to load live: run `pytest tests/ -v` to demonstrate verified calculations and logic, and walk through `docs/final_backtest_report.md` and `docs/phase30_validation_report.md`.
