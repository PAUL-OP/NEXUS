# Phase 36 — SHAP Explainability Report

**Status:** Complete — strictly post-hoc, zero production modifications  
**SHAP Version:** `0.51.0` · **Dataset:** `RELIANCE.NS` (strict maturity-purged chronological split: `n_train_cal = 839`, `n_eval = 366`, last session `2026-12-16`)  
**Script:** [run_phase36_shap.py](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase36_shap/run_phase36_shap.py) · **Outputs:** [phase36_results.json](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase36_shap/phase36_results.json) & `experiments/phase36_shap/plots/*.png`

---

## 1. Models Explained & Exact Output Spaces

| Model | Explainer | Exact Output Explained | Max Additivity Error |
| --- | --- | --- | ---: |
| `XGBoost` | `TreeExplainer` | **Raw multiclass margin** (`output_margin=True`) | `1e-06` |
| `ExtraTrees` | `TreeExplainer` | **Raw multiclass probabilities** | `0.0` |
| `L2 LogisticRegression` | `LinearExplainer` | **Standardized log-odds** (`decision_function`) | `0.0` |

> **Scope Distinction:** These SHAP values explain **raw model outputs only** — they do **not** directly explain post-hoc calibrated probabilities (`isotonic`/`temperature`), adaptive confidence/entropy decision-engine gates, or risk-engine locks (`0.50%`, `1.50%`, `8.00%`). No causal claims are made.

## 2. Top Feature per Class (Mean `|SHAP|`)

| Model | `SELL` | `HOLD` | `BUY` |
| --- | --- | --- | --- |
| `XGBoost` | `factor_volatility` (`0.2104`) | `factor_momentum` (`0.1589`) | **`factor_market_regime`** (`0.1393`) |
| `ExtraTrees` | `factor_volatility` (`0.0204`) | `factor_market_regime` (`0.0059`) | **`factor_market_regime`** (`0.0211`) |
| `LogReg` | `factor_market_regime` (`0.0714`) | `factor_momentum` (`0.1015`) | **`factor_market_regime`** (`0.0675`) |

## 3. Agreement with Logistic Regression Standardized Coefficients (`BUY` Class)
- `LogReg SHAP` vs `|LogReg coef|`: **`ρ = 1.0000`** (exact consistency).
- `XGBoost SHAP` vs `|LogReg coef|`: **`ρ = +0.5000`** (moderate agreement on `factor_market_regime`, tree models weight `factor_volatility` more heavily).
- `ExtraTrees SHAP` vs `|LogReg coef|`: **`ρ = +0.5000`**.

## 4. Saved Plots
- `experiments/phase36_shap/plots/01_global_shap_buy_comparison.png`
- `experiments/phase36_shap/plots/02_local_xgb_buy_last_session.png`
- `experiments/phase36_shap/plots/03_xgb_buy_dependence_top_feature.png`

## 5. Limitations
- Raw SHAP scales differ across models (margin vs probability vs log-odds) and are **never summed/combined directly** across models.
- Moderately correlated inputs (`volatility ↔ market_regime`, `momentum ↔ trend`) share attribution mass.
- Explanations are post-hoc associations on historical data, not causal effects or profitability evidence.
- Production `models/`, `config/*.yaml`, `src/`, `dashboard/`, and `app.py` remain **unchanged**; CatBoost excluded.
