# Phase 39 — NEXUS Trade System Architecture

```mermaid
flowchart LR
    D["NSE Daily OHLCV\n(RELIANCE + 4 Basket)\nNIFTY 50 + India VIX"] --> P["Preprocessing\n(No ffill, RV fallback)"]
    P --> F["5 Causal Factors [-1, +1]\nTrend | Mom | Vol |\nVolPressure | MktRegime"]
    F --> L["Forward Labels\nOpen(T+1)->Open(T+6)\nlabel_maturity_date"]
    L --> M["3-Member XGBoost\n(Frozen v1_base)\n+ Isotonic Calibration"]
    M --> U["Uncertainty Gates\nDisagreement + Entropy"]
    U --> A["One-Way Conservative\nRegime + Perf Adaptation"]
    A --> R["Hard Risk Engine\n0.50%/trade | 2x ATR |\n1.50% daily | 8.00% DD"]
    R --> E["Event-Driven Backtest\nNext-Open Fill + NSE Costs"]
    M --> X["Post-Hoc XAI\n(SHAP + LIME, Raw Outputs)"]
    E --> UI["9-Page Deep-Navy\nStreamlit Terminal\n(Simulation Only)"]
    X --> UI
```

- **Production (`v1_base`, Frozen):** `RELIANCE.NS`, `config/*.yaml`, `models/`.
- **Research / Isolated:** `multi_stock_research/` (4 NSE stocks), `experiments/phase31..37/` (`LogReg_L2`, `Ridge` vol, `SHAP`, `LIME`), `v2 Risk Intelligence`, `v2 Prospective Paper Trading`.
- **Zero live broker integration.**
