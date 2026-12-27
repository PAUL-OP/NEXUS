# Phase 28 — 15-Minute Live Coding Modification Drills

Three small, safe, isolated exercises with exact file targets, tests, and rollback steps.

---

## Drill A: Change a Dashboard Display or Explanation String
- **File:** [dashboard/overview.py](file:///c:/Users/Acer/Desktop/Nexus/dashboard/overview.py)
- **Function:** `render_overview(...)`
- **Change:** Update the `st.caption(...)` line showing risk limits to include `"Stop: 2.0× ATR · Max Hold: 7d"`:
  ```python
  f"Risk Limits: `0.5%`/trade · `2.0× ATR` stop · `7d` max hold · `1.5%` daily lock · `8.0%` max DD lock · `1.0%` monthly eval target."
  ```
- **Verify:**
  ```powershell
  python -c "from streamlit.testing.v1 import AppTest; at = AppTest.from_file('app.py').run(timeout=20); assert not at.exception; print('OK')"
  ```
- **Rollback:** `git checkout -- dashboard/overview.py`

---

## Drill B: Modify a Non-Production Experimental Config & Show Effect
- **File:** [config/paper_trading_v2.yaml](file:///c:/Users/Acer/Desktop/Nexus/config/paper_trading_v2.yaml)
- **Setting:** `risk_sizing.use_quantile_for_sizing` (currently `true`) → change temporarily to `false` (disables quantile-width scaling while keeping `0.5%` risk cap and `1.0×` max mult intact).
- **Verify:**
  ```powershell
  python -c "from src.v2_research.paper_trading import evaluate_paper_decision; r = evaluate_paper_decision('RELIANCE.NS','2026-12-26','2026-12-27',{'factor_trend':0.2},'BUY',1300,25,100000,100000,0.0,False,False,-6.0,0.0,6.0,6.5,'low_volatility'); print('mult:', r.risk_multiplier, 'qty:', r.planned_quantity)"
  ```
  - With `true`: `PI_width = 12.0 > 6.5` scales multiplier down to `0.5417`.
  - With `false`: multiplier stays `1.0000` (still capped at `0.5%` risk).
- **Rollback:** `git checkout -- config/paper_trading_v2.yaml`

---

## Drill C: Add a Risk-Control Edge-Case Test
- **File:** [tests/test_risk.py](file:///c:/Users/Acer/Desktop/Nexus/tests/test_risk.py)
- **Function:** Add `test_zero_or_negative_atr_returns_zero_quantity()`:
  ```python
  def test_zero_or_negative_atr_returns_zero_quantity() -> None:
      res = calculate_position_size(equity=100_000.0, available_cash=100_000.0, entry_price=1300.0, atr=0.0)
      assert res["quantity"] == 0
  ```
- **Verify:** `pytest tests/test_risk.py -v`
- **Rollback:** `git checkout -- tests/test_risk.py`
