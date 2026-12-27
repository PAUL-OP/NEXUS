# Phase 31 — Feature Redundancy & Candidate Discovery Analysis

**Scope:** Strictly analytical — no production features added or removed.

---

## 1. Existing Five-Factor Spearman Correlation Matrix (`RELIANCE.NS`)

| Factor | Trend | Momentum | Volatility | VolPressure | MktRegime |
| --- | ---: | ---: | ---: | ---: | ---: |
| `factor_trend` | `1.0000` | `+0.5134` | `+0.1957` | `+0.2197` | `+0.4181` |
| `factor_momentum` | `+0.5134` | `1.0000` | `+0.0833` | `+0.5331` | `+0.1835` |
| `factor_volatility` | `+0.1957` | `+0.0833` | `1.0000` | `+0.0249` | `+0.5654` |
| `factor_volume_pressure` | `+0.2197` | `+0.5331` | `+0.0249` | `1.0000` | `+0.0770` |
| `factor_market_regime` | `+0.4181` | `+0.1835` | `+0.5654` | `+0.0770` | `1.0000` |

**Redundancy Findings:**
- Moderate overlap exists between **`factor_volatility` ↔ `factor_market_regime`** (`ρ = +0.5654`) because both incorporate rolling volatility percentiles.
- Moderate overlap exists between **`factor_momentum` ↔ `factor_volume_pressure`** (`ρ = +0.5331`) and **`factor_trend` ↔ `factor_momentum`** (`ρ = +0.5134`).
- None of the five pairs exceed `|ρ| > 0.70`, so there is no severe multicollinearity, though effective independent dimensionality is closer to **3–3.5 factors** than 5.

## 2. Candidate Feature Discovery (`RELIANCE.NS`, 5-Session Horizon, BH-FDR)

| Candidate Feature | Causal Rationale | 5d Dir IC (`ρ`) | Dir `q` | 5d Vol IC (`ρ`) | Vol `q` | Max `|ρ|` vs Existing | Most Correlated | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cand_nifty_rs_20` | 20d excess return vs NIFTY 50 | `-0.0794` | `0.0790` | `+0.0271` | `0.3713` | `0.519` | `factor_trend` | **Test in Phase 32** (best low-redundancy dir signal) |
| `cand_range_pct` | `(High-Low)/Close` intraday range | `+0.0102` | `0.7782` | `+0.1729` | `0.0000` | `0.385` | `factor_volatility` | **Test in Phase 32** (independent vol info) |
| `cand_vix_chg_5` | 5d % change in India VIX | `+0.0133` | `0.7782` | `+0.0891` | `0.0032` | `0.194` | `factor_market_regime` | **Test in Phase 32** (low redundancy vol shift) |
| `cand_adx_14` | Wilder ADX(14) trend strength | `+0.0344` | `0.3576` | `-0.0011` | `0.9688` | `0.129` | `factor_trend` | Optional (low redundancy, weak standalone IC) |
| `cand_overnight_gap` | `Open(T)/Close(T-1) - 1` | `+0.0075` | `0.7938` | `-0.0535` | `0.0789` | `0.203` | `factor_momentum` | Low priority (weak) |
| `cand_rel_vol_20` | Volume / 20d mean volume | `-0.0109` | `0.7782` | `+0.0568` | `0.0665` | `0.076` | `factor_market_regime` | Low priority (vol noise) |
| `cand_nifty_rs_5` | 5d excess return vs NIFTY 50 | `-0.0361` | `0.3576` | `-0.0425` | `0.1613` | `0.693` | `factor_momentum` | Skip (redundant with momentum) |
| `cand_rsi_slope_5` | 5d slope of RSI(14) | `-0.0230` | `0.5930` | `-0.0632` | `0.0428` | `0.705` | `factor_momentum` | Skip (redundant) |
| `cand_ema50_dist` | `Close/EMA50 - 1` | `-0.0650` | `0.1639` | `-0.1477` | `0.0000` | `0.876` | `factor_trend` | Skip (redundant) |
| `cand_rsi_14` | Raw RSI(14) | `-0.0427` | `0.2729` | `-0.1500` | `0.0000` | `0.894` | `factor_momentum` | Skip (redundant) |
| `cand_vwap_dev_20` | Close / 20d rolling VWAP - 1 | `-0.0561` | `0.1996` | `-0.1241` | `0.0000` | `0.926` | `factor_momentum` | Skip (redundant) |
| `cand_bb_pctb_20` | Bollinger %B (20, 2) | `-0.0517` | `0.1996` | `-0.1357` | `0.0000` | `0.933` | `factor_momentum` | Skip (redundant) |
| `cand_ema20_dist` | `Close/EMA20 - 1` | `-0.0532` | `0.1996` | `-0.1441` | `0.0000` | `0.944` | `factor_momentum` | Skip (redundant) |
| `cand_atr_pct_252` | Rolling 252d ATR% percentile | `+0.0464` | `0.2461` | `+0.1983` | `0.0000` | `0.946` | `factor_volatility` | Skip (already inside `factor_volatility`) |

**Market Breadth:** Not available in local NSE dataset; excluded rather than fabricated.
