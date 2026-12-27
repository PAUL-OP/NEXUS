# Phase 31 — Exploratory Data Analysis (EDA) Report

**Status:** Analytical only — zero modifications to production models, configs, or trading logic  
**Date:** 2026-12-27  
**Reproducible Script:** [run_eda_signal_audit.py](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase31_eda/run_eda_signal_audit.py)  
**Outputs:** [eda_results.json](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase31_eda/eda_results.json) & `experiments/phase31_eda/plots/*.png`

---

## 1. Repository & Dataset Inventory (Phase 0 Audit)

| Stock | Total Rows | Post-Warmup Rows | Date Range | Warm-Up Start | Missing Factor % | VIX Fallback % |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| `RELIANCE.NS` | `1,255` | `1,223` | `2021-11-29` → `2026-12-24` | `2022-01-12` | `0.000%` | `0.56%` |
| `HDFCBANK.NS` | `1,013` | `981` | `2021-11-29` → `2025-12-31` | `2022-01-12` | `0.000%` | `0.49%` |
| `INFY.NS` | `1,013` | `981` | `2021-11-29` → `2025-12-31` | `2022-01-12` | `0.000%` | `0.49%` |
| `TCS.NS` | `1,013` | `981` | `2021-11-29` → `2025-12-31` | `2022-01-12` | `0.000%` | `0.49%` |
| `ICICIBANK.NS` | `1,013` | `981` | `2021-11-29` → `2025-12-31` | `2022-01-12` | `0.000%` | `0.49%` |

- **Production pipeline verified:** `src/data/preprocessing.py` → `src/features/feature_pipeline.py` (5 causal day-`T` factors bounded in `[-1, +1]`) → `src/labels/target_generator.py` (`Open(T+1)` → `Open(T+6)` net of `0.37%` RT cost, explicit `label_maturity_date`) → `src/backtesting/engine.py` (monthly retraining enforces `index < dt` and `label_maturity_date < dt` with internal train/cal purge).
- **Disclosure:** `2024–2025` is previously examined validation data and `2026` was previously used for diagnostics/tuning; neither is untouched out-of-sample data.

## 2. Five-Factor Summary Statistics (`RELIANCE.NS`, `N = 1,223`)

| Factor | Mean | Median | Std | Min | Max | Skew | Missing % | `|z|>3` Outlier % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `factor_trend` | `-0.0170` | `-0.0332` | `0.3867` | `-0.8263` | `0.8599` | `+0.1070` | `0.0%` | `0.0%` |
| `factor_momentum` | `-0.0014` | `-0.0018` | `0.3127` | `-0.7240` | `0.7711` | `+0.0318` | `0.0%` | `0.0%` |
| `factor_volatility` | `+0.0625` | `+0.0675` | `0.6047` | `-1.0000` | `0.9921` | `-0.0552` | `0.0%` | `0.0%` |
| `factor_volume_pressure` | `-0.0189` | `-0.0293` | `0.3921` | `-0.8458` | `0.8909` | `+0.0506` | `0.0%` | `0.0%` |
| `factor_market_regime` | `-0.1430` | `-0.0210` | `0.5397` | `-1.0000` | `0.8854` | `-0.0935` | `0.0%` | `0.0%` |

## 3. Market-Regime Segmentation (`RELIANCE.NS`, 5-Session Forward Horizon)

| Regime | Sessions | Share % | Mean 5d Gross % | Mean 5d Net % | % Net > 0 | Mean 5d Forward RV % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bullish` | `422` | `34.51%` | `+0.075%` | `-0.295%` | `46.88%` | `18.08%` |
| `bearish` | `309` | `25.27%` | `-0.105%` | `-0.475%` | `43.04%` | `21.64%` |
| `sideways` | `262` | `21.42%` | `-0.451%` | `-0.821%` | `38.55%` | `16.42%` |
| `high_volatility` | `230` | `18.81%` | `+0.949%` | `+0.579%` | `55.22%` | `24.87%` |

> **Key EDA Observation:** On `RELIANCE.NS`, `high_volatility` episodes were associated with rebound rallies (`+0.579%` mean 5d net return), while `sideways` regimes suffered the worst mean net return (`-0.821%`) due to flat price drift minus `0.37%` RT transaction costs. This is an exploratory observation, not a trading rule.

## 4. Saved Plots
- `experiments/phase31_eda/plots/01_factor_distributions.png`
- `experiments/phase31_eda/plots/02_factor_correlation_heatmap.png`
- `experiments/phase31_eda/plots/03_factor_ic_horizons.png`
- `experiments/phase31_eda/plots/04_yearly_factor_stability.png`
- `experiments/phase31_eda/plots/05_target_class_distribution.png`
- `experiments/phase31_eda/plots/06_regime_segmentation.png`
