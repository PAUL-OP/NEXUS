# Phase 26 — Pre-Registered Prospective Paper-Trading Protocol

> **Simulation Only:** No live broker integration, API keys, or real-money order execution.

## 1. Frozen Configuration & Artifacts
- **Config File:** [paper_trading_v2.yaml](file:///c:/Users/Acer/Desktop/Nexus/config/paper_trading_v2.yaml) (`model_version: v2_research_frozen_phase25`)
- **Artifact Hashes:** [artifact_hashes.json](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase25/artifact_hashes.json)
- **Universe:** `RELIANCE.NS`, `HDFCBANK.NS`, `INFY.NS`, `TCS.NS`, `ICICIBANK.NS`
- **No Retraining / Tuning:** Checkpoints, thresholds, and risk rules are strictly frozen during the prospective period.

## 2. Preserved Phase 25 Findings Governing Design
- **Regime Classifier (`use_regime_for_sizing: false`):** Did **not** beat the persistence baseline on `0 / 5` stocks; therefore logged for research **only** and disabled for risk sizing.
- **Quantile Estimator (`use_quantile_for_sizing: true`):** Useful conditional uncertainty at `1–5` sessions (`width_vs_err_rho > 0` on `5/5` stocks); `10`-session high-volatility undercoverage is documented as a known limitation.
- **Hard Limits (Non-Negotiable):** `0.5%` max planned risk/trade, `1.0×` max exposure multiplier, `1.5%` daily loss lock, `8%` max drawdown lock, cash constraint, and `2.5× ATR` / `7`-session max hold.

## 3. Data Quality & Logging Requirements
Every daily decision is appended to `data/paper_trading_v2/decisions.jsonl` with:
- UTC timestamp, market date, symbol, `model_version`, `config_sha256`, `is_simulated: true`
- `data_status` (stale `> 5` calendar days, NaN features, or invalid price/ATR → rejected as `HOLD`)
- Input feature snapshot, `q10 / q50 / q90 / interval_width`, `predicted_regime_research_only`
- Entry signal, final action, rejection reason, `risk_multiplier`, `planned_quantity`, `planned_risk_pct`, and `PaperOrderAudit` violations list.

## 4. Evaluation Criteria (Untouched Post-2026 Observations Only)
After accumulating genuinely new post-2026 observations (target minimum: `>= 30` completed trades across the basket):
- Report net return after NSE delivery costs (`0.37%` RT baseline), MaxDD, profit factor, win rate, exposure, avg planned risk, tail losses, and realized 1/3/5/10-session quantile coverage.
- Run `>= 1,000` correlated block-bootstrap resamples (`B = 5, 10, 20`) and report 95% CIs.
- Do **not** claim profitability based on small trade counts or incomplete forward outcomes.
