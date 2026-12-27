# NEXUS Trade — 3–5 Minute Hackathon Demo Script

## Sequence

1. **Problem & System Overview (`0:45`)**
   - Launch `streamlit run app.py` and open **Tab 1: Overview**.
   - Explain the problem: fixed indicator thresholds fail across shifting NSE regimes. NEXUS Trade combines 5 causal factors, a 3-member XGBoost ensemble, uncertainty gating, dual adaptation, and hard risk limits (simulation only).
2. **Five-Factor Analysis (`0:45`)**
   - Open **Tab 2: Five Factors**.
   - Walk through the five normalized `[-1, +1]` scores (`Trend`, `Momentum`, `Volatility`, custom `Volume-Pressure Imbalance`, `Market Regime`) and their live indicator readouts.
3. **AI Decision, Uncertainty & Explainability (`1:00`)**
   - Open **Tab 3: AI Decision & Uncertainty** and **Tab 7: Explainability**.
   - Show the calibrated `BUY/HOLD/SELL` probabilities, disagreement, normalized entropy, adaptive threshold, and full reasoning text — plus the separate post-decision retrospective expander (proving zero look-ahead).
4. **Adaptation & Risk Management (`0:45`)**
   - Open **Tab 4: Adaptive Intelligence** and **Tab 5: Risk Management**.
   - Highlight the threshold history chart, `0.5%` risk budget, `2× ATR` trailing stop, `1.5%` daily loss lock, and `8%` max drawdown lock.
5. **Backtest, Ablations & Honest Limitations (`1:00`)**
   - Open **Tab 6: Backtest & Ablation**.
   - Show capital preservation on `RELIANCE.NS` (2026: `+0.50%`, `0.81%` MaxDD vs Buy & Hold `-20.59%`, `25.67%` MaxDD) AND disclose honestly that the 5-stock 2024–2025 validation showed **no directional alpha** after `0.37%` RT NSE delivery costs.
6. **Research Extension & Prospective Paper Trading (`0:30`)**
   - Briefly show **Tab 8 (`v2 Risk Intelligence`)** and **Tab 9 (`v2 Prospective Paper Trading`)**, noting they are strictly isolated experimental views with `use_regime_for_sizing: false`.

## Fallback Plan (If Live Network or App Fails)
- All processed datasets (`data/processed/`), reports (`data/reports/`), and frozen models (`models/`) are stored locally — the app runs **100% offline** with no Yahoo Finance call required.
- If Streamlit fails to launch, walk through [final_backtest_report.md](file:///c:/Users/Acer/Desktop/Nexus/docs/final_backtest_report.md) and [hackathon_design_and_ai_log.md](file:///c:/Users/Acer/Desktop/Nexus/docs/hackathon_design_and_ai_log.md), and run `pytest tests/ -v` (`28 passed`).
