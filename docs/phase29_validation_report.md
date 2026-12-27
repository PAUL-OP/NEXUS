# Phase 29 — Terminal Validation Report

## New Features Added
- [src/utils/trade_simulator.py](file:///c:/Users/Acer/Desktop/Nexus/src/utils/trade_simulator.py) — Reuses production `calculate_position_size`, `compute_initial_stop`, and `compute_nse_delivery_cost`. Hard-rejects invalid inputs or risk budgets `> 0.50%`.
- [dashboard/stock_terminal.py](file:///c:/Users/Acer/Desktop/Nexus/dashboard/stock_terminal.py) — Dedicated 5-stock Stock Analysis Terminal with candlestick + volume charts, explicit `PROCESSED / CACHED / UNAVAILABLE` source badges, and non-fabricated decision availability.
- [dashboard/trade_simulator_ui.py](file:///c:/Users/Acer/Desktop/Nexus/dashboard/trade_simulator_ui.py) — Interactive hypothetical trade simulator UI.
- [app.py](file:///c:/Users/Acer/Desktop/Nexus/app.py) — Preserves all 9 prior tabs and adds **Stock Terminal** and **Trade Simulator** (`11` tabs total).
- [tests/test_phase29_terminal.py](file:///c:/Users/Acer/Desktop/Nexus/tests/test_phase29_terminal.py) — Unit tests for sizing, stop-loss, round-trip costs, invalid inputs, and hard `0.50%` risk ceiling enforcement.

## Production & Experimental Separation
- Zero changes to `config/*.yaml`, `models/`, `src/intelligence/`, `src/backtesting/`, or historical `data/reports/*`.
- `use_regime_for_sizing: false` remains enforced in `config/paper_trading_v2.yaml`.

## Incomplete / Out-of-Scope by Design
- Live real-time market feeds and broker order execution remain intentionally excluded.
- Precomputed `v1_base` decision logs in Tab 8 (`Stock Terminal`) are available for `RELIANCE.NS` only; other 4 stocks honestly display `"Unavailable"` rather than fabricating historical predictions.
