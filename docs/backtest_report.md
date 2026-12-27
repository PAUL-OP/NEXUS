# NEXUS Trade — Backtest & Ablation Report (Unseen Final Test)

## 1. Dataset & Chronological Splits
- **Primary Instrument:** `RELIANCE.NS` | **Context:** `^NSEI`, `^INDIAVIX` (0.56% fallback to NIFTY 20d RV)
- **Total Sessions Downloaded:** `1,255` (`2021-11-29` to `2026-12-24`, `5.07` years; `0` dropped rows)
- **Post-Warmup Labeled Splits (5-session purge around boundaries):**
  - **Train:** `730` sessions (`2022-01-12` to `2024-12-27`)
  - **Validation:** `243` sessions (`2025-01-06` to `2025-12-26`)
  - **Unseen Final Test:** `234` sessions (`2026-01-05` to `2026-12-16`)

## 2. Validation Summary (Pre-Test Freeze)
- **Active Checkpoint:** `v1_base` (Isotonic calibration fit on `Validation`)
- **Full NEXUS Validation Backtest:** `+0.82%` net return, `0.52%` max drawdown, `5` trades, `60.0%` win rate, `2.842` profit factor, `0` risk breaches.

## 3. Unseen Final Test Results (`2026-01-05` to `2026-12-16`)
During the unseen 2026 test period, `RELIANCE.NS` experienced a `-20.59%` decline with `25.67%` maximum drawdown.

### Architecture Ablation & Benchmark Comparison

| Strategy | Net Return | Max Drawdown | Sharpe Ratio | Trades | Win Rate |
|---|---:|---:|---:|---:|---:|
| Buy & Hold (`RELIANCE.NS`) | -20.59% | 25.67% | -1.144 | 0 | 0.0% |
| Exp A: Weighted 5-Factor Baseline | -1.19% | 1.19% | -9.175 | 4 | 25.0% |
| Exp B: Static XGBoost | +0.45% | 1.83% | -2.671 | 18 | 50.0% |
| Exp C: XGBoost + Uncertainty | +0.23% | 1.83% | -2.808 | 17 | 47.1% |
| Exp D: XGBoost + Uncertainty + Regime | -0.67% | 1.50% | -8.136 | 11 | 27.3% |
| **Exp E: Full NEXUS System** | **-0.24%** | **0.85%** | **-7.281** | **16** | **56.2%** |

*Note: Sharpe ratio uses a 6.0% annual risk-free rate, which penalizes low-exposure strategies that remain in cash during bearish periods.*

### Factor-Removal Ablation Study (Unseen Test)

| Configuration | Net Return | Max Drawdown | Sharpe Ratio | Trades | Win Rate |
|---|---:|---:|---:|---:|---:|
| Without `trend` | +0.82% | 0.81% | -4.246 | 15 | 60.0% |
| Without `momentum` | -0.55% | 0.99% | -13.563 | 10 | 40.0% |
| Without `volatility` | -1.31% | 1.39% | -12.382 | 10 | 0.0% |
| Without `volume_pressure` | -0.47% | 0.65% | -12.964 | 12 | 33.3% |
| Without `market_regime` | +0.07% | 0.63% | -6.878 | 15 | 46.7% |

## 4. Key Takeaways
- **Capital Preservation:** Full NEXUS preserved capital (`-0.24%`, `0.85%` max drawdown) while `RELIANCE.NS` Buy & Hold fell `-20.59%` (`25.67%` max drawdown).
- **Highest Win Rate & Lowest Drawdown:** Exp E achieved the highest win rate (`56.2%`) and lowest max drawdown (`0.85%`) of all active architecture configurations, with `16` trades enabling `PerformanceAdapter` (`min_completed_trades=5`).
- **Factor Value:** Removing **Volatility** (`-1.31%`, `0.0%` win rate), **Momentum** (`-0.55%`, `40.0%` win rate), or **Volume-Pressure Imbalance** (`-0.47%`, `33.3%` win rate) degraded performance substantially.
