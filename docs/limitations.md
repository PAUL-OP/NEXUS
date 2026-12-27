# NEXUS Trade — Limitations & Exclusions

1. **Historical Daily Simulation Only:** No broker API integration, live order routing, or intraday execution.
2. **Long-Only Equity Delivery:** Short selling, futures, options, and margin/leverage are excluded.
3. **Single-Stock Scope:** Evaluated on `RELIANCE.NS` only; cross-sectional portfolio diversification is not included.
4. **No News or Social Sentiment:** Decisions rely strictly on price, volume, NIFTY 50, and India VIX market data.
5. **Ensemble Non-Independence:** The three XGBoost members share overlapping historical training data, so ensemble disagreement measures model sensitivity rather than true statistical independence.
6. **Gap Risk & Slippage:** Simulated stops handle gap-down opens at the next open price with 5 bps slippage, but real-world liquidity shocks can exceed modeled slippage.
7. **3-Class Probability Compression:** On daily equity returns, 5-session forward movements have low signal-to-noise ratio, keeping calibrated class probabilities moderate (`~0.35–0.50`) and requiring calibrated thresholds rather than naive `>0.55` cutoffs.
