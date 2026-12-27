# Phase 28 — Judge Question Simulation (28 Technical Q&As)

All answers are grounded in the actual NEXUS Trade codebase and verified experimental reports.

1. **Why these five factors?**
   They cover orthogonal market dimensions required for daily NSE equity decisions: Trend (`EMA 20/50/200`), Momentum (`RSI 14`, `ROC 5/10`), Volatility (`ATR%`, `RV 20`), custom Volume-Pressure Imbalance (`RelVol`, `CLV`, `OBV momentum`), and Market Regime (`NIFTY 50` trend + `India VIX` / 20d RV fallback).
2. **Why XGBoost instead of deep learning?**
   Daily tabular equity data (`~1,223` post-warmup sessions) is low-sample and noisy. Gradient-boosted trees handle nonlinear interactions and regularization (`max_depth=3`, L1/L2) better than deep nets with far lower overfitting risk.
3. **How are factor scores calculated and bounded?**
   Each factor combines normalized underlying indicators using strictly causal rolling 252-day z-scores passed through `tanh(z / 2)` (`src/features/normalization.py`) and clipped to `[-1, +1]`.
4. **What is Volume-Pressure Imbalance (custom factor)?**
   Defined in `src/features/volume_pressure.py` as `0.35 * norm(RelVol * CLV) + 0.30 * norm(OBV_momentum) + 0.35 * CLV`. It measures whether volume activity supports observed closing price location — without claiming participant identity (e.g., institutional flow).
5. **How does BUY / SELL / HOLD work?**
   Centralized in `src/intelligence/decision_engine.py`. `HOLD` is a first-class decision whenever confidence `< T_adaptive`, disagreement `> 0.12`, normalized entropy `> 0.980`, or any risk lock is active. Long-only: `SELL` while flat returns `HOLD`.
6. **How is uncertainty calculated?**
   Three-member XGBoost ensemble (`seeds=[42, 137, 256]`) outputs mean calibrated probabilities, mean class standard deviation (**disagreement**), and normalized Shannon entropy `H = -Σ P_i log(P_i) / log(3)` (`src/intelligence/uncertainty.py`).
7. **How are entry and exit prices determined?**
   Signals generated after `Close(T)` execute at `Open(T+1) ± 5 bps` slippage (`src/backtesting/engine.py`). Exits occur on `ml_sell`, `7`-session max hold, `2.0× ATR` trailing stop (production), or gap-down open (`Open <= stop`).
8. **How is position sizing calculated?**
   `src/risk/position_sizing.py`: `quantity = min(floor((equity * 0.005 * risk_mult) / (atr_mult * ATR)), floor(min(cash, 0.95 * equity) * 0.995 / price))`, verified down to cash-plus-cost affordability.
9. **How are transaction costs handled?**
   `src/backtesting/costs.py` models NSE equity delivery: Brokerage `0.03%` (₹20 cap), STT `0.1%` buy/sell, Exchange `0.00322%`, SEBI `0.0001%`, GST `18%`, Stamp Duty `0.015%` buy-side, plus `5 bps`/side slippage (`~0.37%` RT).
10. **What is the profit target?**
    `1.0%` monthly **evaluation target** (`config/risk_config.yaml`). It is strictly a reporting metric — failing to hit it never forces trades or raises risk.
11. **How was data leakage detected?**
    Phase 16's automated audit found that `dt - 10 calendar days` in monthly retraining violated the 7-trading-session maturity gap on `136 / 492` sessions due to holidays/weekends.
12. **How was leakage fixed?**
    Phase 17 added explicit `label_maturity_date` timestamps (`Open(T+6)`) in `src/labels/target_generator.py` and enforced `index < dt` AND `label_maturity_date < dt` plus an internal train/calibration purge (`0` violations verified).
13. **Why was label maturity important?**
    With a 5-session forward horizon (`Open(T+1) → Open(T+6)`), training on rows whose outcome has not yet occurred leaks future prices into the model and inflates backtest metrics.
14. **Why didn't temperature scaling enter production?**
    In Phase 14/17/18, temperature scaling vastly improved calibration (`ECE: 0.028` vs `0.176` isotonic), but compressed `max_prob` (median `0.382`) below the `0.40` gate, collapsing trade count (`8–14` vs `43`) and worsening per-trade PF (`0.072–0.212` vs `0.523`).
15. **Why did the Phase 24 regime classifier fail?**
    In Phase 25, it lost to the simple causal **persistence baseline** (predict current regime) on **0 / 5** NSE stocks (`30.9%–47.3%` vs `42.4%–52.1%` accuracy). Therefore `use_regime_for_sizing` is strictly `false` in Phase 26.
16. **Did quantile uncertainty work?**
    Partially: `80%` PI coverage is solid at `1–5` sessions (`71%–87%`) with positive width-vs-`|error|` correlation on `5/5` stocks, but undercovers at `10` sessions in high-volatility (`INFY.NS` `61.3%`).
17. **Why did you reconcile a `₹371.57` PnL discrepancy in Phase 19?**
    Phase 20 verified `net_pnl` was cash-flow exact (`exit_inflow - entry_outflow`), deducting slippage once. The display subtraction `gross_pnl - total_costs` double-counted slippage (`₹371.58`) because `gross_pnl` already used slipped fill prices. Reconciled diff: `₹0.01`.
18. **How do you know the backtest is not overfitted?**
    We use purged chronological splits, correlated multi-stock block bootstrap (`B=5, 10, 20`), cross-stock validation on a pre-registered 5-stock basket, and explicitly label `2024–2025` and `2026` as previously examined — never claiming untouched OOS.
19. **Why is the system not currently profitable across the 5-stock basket?**
    Phase 22 showed full 5-factor XGBoost has `Spearman ρ = -0.0006` (`p = 0.9754`) on 5-session forward net returns; `BUY` and `SELL` earn virtually identical gross returns, which cannot beat `0.37%` RT NSE delivery costs.
20. **What is the difference between production and experimental models?**
    Production (`v1_base`, Tabs 1–7, `config/*.yaml`) is frozen. Experimental (`v2_research`, Tabs 8–9, `config/paper_trading_v2.yaml`) is isolated and never alters production decisions.
21. **What happens when market data is missing or stale?**
    For `RELIANCE.NS`, missing OHLCV rows are dropped (never forward-filled). For `^INDIAVIX`, missing rows fall back to NIFTY 20d realized volatility (`vix_is_fallback`). In Phase 26 paper trading, stale (`>5d`) or NaN features reject the order as `HOLD`.
22. **How are hard risk limits enforced?**
    `RiskMonitor` enforces `1.5%` daily loss lock (resets next session) and `8.0%` max drawdown lock (persists across sessions). Phase 16 proved even a `P_buy = 0.99` signal cannot bypass them.
23. **Can gap-down openings exceed the 0.5% risk budget?**
    Yes — Phase 21 showed `HDFCBANK.NS` worst loss was `-0.882%` at `2.0× ATR` due to overnight gap-down. Wider stops (`2.5× ATR`) lower share count and cut worst gap loss to `-0.714%`.
24. **Why did `2.5× ATR` beat `2.0× ATR`?**
    Across `5/5` NSE stocks in Phase 21, `2.5× ATR` improved net return, MaxDD, win rate, and stop frequency (gap-downs fell `15 → 4`) while keeping rupee risk constant at `0.5%`.
25. **Why didn't you auto-promote `2.5× ATR` to production?**
    Per hackathon governance, production parameters remain frozen unless explicitly approved after prospective evaluation.
26. **How is the code tested?**
    `pytest tests/ -v` runs **28 automated tests** covering data validation, causality/no-leakage, label maturity, calibration, uncertainty, adaptation, risk locks, accounting, v2 risk controller, and paper-trading audits.
27. **Does it connect to a live broker?**
    No. All execution is strictly simulated historical or prospective paper trading with zero credentials or order routing.
28. **What would you improve next?**
    Add orthogonal non-price alpha inputs (NSE bhavcopy delivery %, earnings/fundamentals), test longer horizons (`20–60d` cross-sectional momentum), and gather untouched post-2026 paper-trading observations.
