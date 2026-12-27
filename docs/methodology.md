# NEXUS Trade — Methodology

## 1. Data Pipeline & Corporate Actions
- **Instruments:** `RELIANCE.NS` (primary), `^NSEI` (NIFTY 50 context), `^INDIAVIX` (volatility context).
- **No Forward-Filling of Tradable Stock:** Missing `RELIANCE.NS` OHLCV rows are dropped rather than fabricated.
- **Corporate Action Separation:** Technical indicators and forward return labels use `Adj Open/High/Low/Close` (scaled by `Adj Close / Close`), while simulated execution uses unadjusted `Open/High/Low/Close`.
- **India VIX Fallback:** Any session missing `^INDIAVIX` uses NIFTY 50 20-day annualized realized volatility (`NIFTY_RV20`), flagged via `vix_is_fallback`.

## 2. Five-Factor Feature Engineering (Strictly Causal)
All factors are normalized using rolling historical statistics (252-day window) and bounded in `[-1, +1]`:
1. **Trend Strength:** Weighted composite of normalized `EMA20/EMA50 - 1`, `EMA50/EMA200 - 1`, and `Close/EMA20 - 1`.
2. **Momentum:** Weighted composite of centered `RSI(14)`, normalized `ROC(5)`, and normalized `ROC(10)`.
3. **Volatility:** Signed transformation `1 - 2 * volatility_percentile` from rolling percentiles of `ATR(14)%` and 20-day realized volatility.
4. **Volume-Pressure Imbalance (Custom Factor):** Weighted composite of `Relative Volume * CLV`, normalized `OBV momentum`, and `CLV`.
5. **Market Regime:** Four-state classifier (`bullish`, `bearish`, `sideways`, `high_volatility`) using NIFTY 50 EMA spread and VIX/RV percentile (`>= 80` triggers `high_volatility`), paired with a scalar factor score.

## 3. Target Labels & Chronological Splitting
- **5-Session Forward Horizon:** Signal after close of day `T` -> `Entry = Open(T+1)`, `Exit = Open(T+6)`.
- **Net Return:** `(Adj Open(T+6) / Adj Open(T+1)) - 1 - estimated_round_trip_cost` (`0.3700%`).
- **Classes:** `BUY` (`> +0.75%`), `SELL` (`< -0.75%`), `HOLD` (between).
- **Purged Splits:** 60% Train / 5-session purge / 20% Validation / 5-session purge / 20% Unseen Test.

## 4. Ensemble, Calibration & Uncertainty
- **Three-Member XGBoost Ensemble:** Three `multi:softprob` models (`seeds=[42, 137, 256]`) with chronological window diversity.
- **Isotonic Calibration:** Fit on the chronological validation split (never on the unseen test split).
- **Uncertainty Gates:** Mean probability must exceed `T_adaptive`; ensemble disagreement `<= 0.12`; normalized Shannon entropy `H <= 0.965`. Any gate failure returns `HOLD`.

## 5. Dual Adaptive Intelligence & Risk Management
- **Adaptation A (Market Regime):** Adds regime threshold penalties (`bullish: +0.00`, `sideways: +0.03`, `bearish: +0.04`, `high_volatility: +0.06`) and scales risk allocation (`100%`, `80%`, `75%`, `50%`).
- **Adaptation B (Historical Performance):** Over a rolling window of 30 matured closed trades (inactive below 10 trades), negative expectancy or drawdown > 3% adds up to `+0.08` threshold penalty and reduces risk allocation to `60%`. Winning streaks never increase risk above `100%`.
- **Dynamic Risk Controls:** ₹1,00,000 initial capital, 0.5% equity risk per trade, `2 × ATR(14)` initial and monotonic trailing stop, 95% max exposure, 1.5% daily loss lock, and 8% overall drawdown lock.
