# NEXUS Trade — Consolidated Final Backtest Report

> **Honest Data-Status Labeling:**
> - **2024–2025 (`2024-01-01` to `2025-12-26`)** is classified as **previously examined validation data** (used across Phases 12–25).
> - **2026 (`2026-01-05` to `2026-12-16`)** was **previously used for tuning/diagnostics** (Phases 12–13).
> - **Neither period is untouched out-of-sample data.** Untouched prospective evidence is being staged via the frozen Phase 26 paper-trading engine (`config/paper_trading_v2.yaml`).

---

## 1. Data Sources, Universe & Methodology

- **Data Source:** Yahoo Finance (`yfinance`) daily OHLCV, `2021-11-29` to `2026-12-24` (`5.07` years, `1,255` sessions for `RELIANCE.NS`, `0` dropped rows).
- **Contextual Series:** NIFTY 50 (`^NSEI`) and India VIX (`^INDIAVIX`, with `0.56%` fallback to NIFTY 20-day realized volatility).
- **Multi-Stock Pre-Registered Basket (Phases 21–25):** `RELIANCE.NS`, `HDFCBANK.NS`, `INFY.NS`, `TCS.NS`, `ICICIBANK.NS` (`2021-11-27` to `2025-12-26`).
- **Corporate Actions:** Returns & indicators use adjusted OHLC; simulated fills use raw unadjusted OHLC.
- **Labeling & Splits:** 5-session forward open-to-open net return (`Open(T+1) → Open(T+6) - 0.37%` RT cost), classes `BUY (> +0.75%)`, `SELL (< -0.75%)`, `HOLD`. Chronological splits with **5-session purge** and explicit **`label_maturity_date`** enforcement in monthly retraining (`0` leakage violations audited in Phase 17).
- **Execution & Costs:** Signal at `Close(T)` fills at `Open(T+1) ± 5 bps` slippage. Statutory NSE equity delivery charges: Brokerage `0.03%` (₹20 cap), STT `0.1%` buy/sell, Exchange `0.00322%`, SEBI `0.0001%`, GST `18%`, Stamp Duty `0.015%` buy-side (`~0.37%` round-trip at `5 bps`/side).
- **Risk Limits:** `₹1,00,000` initial capital, `0.5%` risk/trade, `2.0× ATR` production stop (`2.5× ATR` experimental), `7`-session max hold, `1.5%` daily loss lock, `8.0%` max drawdown lock, `1.0%` monthly evaluation target (reporting only).

---

## 2. Five-Factor Architecture & Ablation Findings

| # | Factor | Inputs | Rationale | Known Failure Mode |
|---|---|---|---|---|
| 1 | **Trend Strength** | `EMA 20 / 50 / 200` | Captures directional trend structure | Lags reversals; Phase 22 ablation showed removing it improved mean net BT (`-1.47% → -0.50%`) |
| 2 | **Momentum** | `RSI(14)`, `ROC(5)`, `ROC(10)` | Measures speed/strength of price change | Whipsaws in range-bound regimes; best single-factor calibration (`log_loss=1.170`, `ρ=+0.039`) |
| 3 | **Volatility** | `ATR(14)%`, `RV(20)` | Signed risk intensity (`1 - 2×pct`) | Does not predict direction, only risk; best single-factor BT (`+0.06%`, `35.4%` bal acc) |
| 4 | **Volume-Pressure Imbalance (Custom)** | `RelVol`, `CLV`, `OBV momentum` | Custom market-pressure confirmation factor (no participant-identity claim) | High volume without directional follow-through creates noise (`ρ=+0.004` alone) |
| 5 | **Market Regime** | NIFTY `EMA 20/50`, VIX/`RV` pct | 4-state context (`bullish/bearish/sideways/high_vol`) | High-volatility regime had mixed behavior (strong in 2024–2025, weak in 2026) |

---

## 3. Verified Results — Separate Configurations & Periods

### A. `RELIANCE.NS` — `2026-01-05..2026-12-16` (Corrected Engine, Production `2.0× ATR`, *Previously Used for Diagnostics*)
*Source: Phase 17 (`docs/phase17_corrected_baseline_report.md`)*

| Strategy | Net Return | Max DD | Profit Factor | Win Rate | Trades | Exposure |
|---|---:|---:|---:|---:|---:|---:|
| Buy & Hold (`RELIANCE.NS`) | -20.59% | 25.67% | — | — | 0 | ~99% |
| Weighted 5-Factor Baseline | -1.19% | 1.19% | — | 25.00% | 4 | — |
| Static XGBoost | +0.45% | 1.83% | 1.145 | 50.00% | 18 | 4.56% |
| XGB + Uncertainty | +0.23% | 1.83% | 1.072 | 47.06% | 17 | 4.28% |
| XGB + Uncertainty + Regime | -0.67% | 1.50% | 0.484 | 27.27% | 11 | 1.63% |
| **Full NEXUS (Corrected)** | **+0.50%** | **0.81%** | **1.546** | **61.54%** | **13** | **1.78%** |

### B. Five-Stock NSE Basket — `2024-01-01..2025-12-26` (*Previously Examined Validation Data*)
*Source: Phase 21 (`docs/phase21_robustness_generalization_report.md`) & Phase 22 (`docs/phase22_signal_edge_investigation_report.md`)*

| Stock | `2.0× ATR` (Prod) Ret / DD / PF / WR / Trades | `2.5× ATR` (Exp) Ret / DD / PF / WR / Trades |
|---|---|---|
| `RELIANCE.NS` | -1.97% / 2.73% / 0.523 / 51.2% / 43 | -1.59% / 2.20% / 0.564 / 55.0% / 40 |
| `HDFCBANK.NS` | -1.79% / 2.08% / 0.696 / 42.9% / 42 | -1.15% / 1.46% / 0.728 / 46.2% / 39 |
| `INFY.NS` | -1.42% / 2.69% / 0.655 / 32.3% / 31 | -0.99% / 1.90% / 0.662 / 33.3% / 30 |
| `TCS.NS` | -1.30% / 1.55% / 0.471 / 38.5% / 26 | -0.83% / 1.03% / 0.510 / 41.7% / 24 |
| `ICICIBANK.NS` | -1.22% / 1.42% / 0.435 / 28.6% / 21 | -1.07% / 1.19% / 0.316 / 30.0% / 20 |
| **Equal-Weight Portfolio** | **-1.50% / 1.81%** (`B=10` CI `[-2.98%, -0.21%]`) | **-1.09% / 1.32%** (`B=10` CI `[-2.23%, -0.07%]`) |

*Benchmarks on same 2024–2025 5-stock basket:* Buy & Hold `+13.81%` mean (`24.30%` MaxDD); Weighted Baseline `-1.10%` mean (`2.64%` MaxDD, `64` trades); Static XGBoost (`2.5× ATR`) `-1.47%` mean (`2.34%` MaxDD, `168` trades).

---

## 4. Statistical Uncertainty & Honest Limitations

- **No Demonstrated Directional Alpha:** Across `2,448` pooled 2024–2025 predictions, `Spearman ρ = -0.0006` (`p = 0.9754`), and `BUY` vs `SELL` gross returns are nearly identical across 1–10 sessions.
- **Confirmed Engineering Strengths:** Leakage-free event-driven execution (`0` violations), exact cash-flow accounting (`₹0.01` reconciliation), airtight risk locks (`1.5%` daily, `8%` max DD, `0.5%` risk budget), and calibrated short-horizon quantile uncertainty (`76%–83%` 80% PI coverage at 1–5d).
- **Next Validation:** Prospective paper trading (`config/paper_trading_v2.yaml`) on genuinely new post-2026 observations.
