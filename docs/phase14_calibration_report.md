# NEXUS Trade — Phase 14: Probability Calibration Diagnostics and Repair

> **Compliance Note:** Production configuration (`config/*.yaml`), XGBoost architecture, trading thresholds, risk limits, holding periods, model checkpoints (`v1_base`), and existing `data/reports/*` files were **not modified**. All walk-forward calibration experiments were conducted strictly on **pre-2026 data (`2022-01-12` to `2025-12-26`)**; the 2026 period was not used for tuning or evaluation.

---

## 1. Initial Audit of Existing Calibration Pipeline

- **Where XGBoost Probabilities Are Generated:** [ensemble.py](file:///c:/Users/Acer/Desktop/Nexus/src/models/ensemble.py) (`NexusEnsemble._raw_member_stats`) calls `m.predict_proba(X)` on each of the three `XGBClassifier` (`multi:softprob`) members, averages them into `mean_probs` (`(N, 3)`), and normalizes rows to sum to `1.0`.
- **How Isotonic Calibration Is Fitted:** [calibration.py](file:///c:/Users/Acer/Desktop/Nexus/src/models/calibration.py) (`MulticlassProbabilityCalibrator.fit`) fits **three separate one-vs-rest** `IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")` models (one per class: `0=SELL`, `1=HOLD`, `2=BUY`), then clips outputs to `[1e-6, 1.0]` and renormalizes rows.
- **How Calibration Data Is Selected:** Passed as `val_df` to `NexusEnsemble.fit(...)`. During monthly retraining in [engine.py](file:///c:/Users/Acer/Desktop/Nexus/src/backtesting/engine.py), `eligible_hist` is filtered strictly to `index <= dt - 10 days` (matured 5-session labels only) and split 80/20 chronologically into `tr_sub` and `cal_sub`. **No future information enters calibration.**
- **How Probabilities Flow Downstream:** `predict_with_uncertainty` returns `prob_sell`, `prob_hold`, `prob_buy` (calibrated) alongside `disagreement` (computed on raw member probabilities). [uncertainty.py](file:///c:/Users/Acer/Desktop/Nexus/src/intelligence/uncertainty.py) computes `max_prob`, `predicted_action`, and `normalized_entropy` on the calibrated probabilities, which then feed [decision_engine.py](file:///c:/Users/Acer/Desktop/Nexus/src/intelligence/decision_engine.py).
- **Root Cause of Tail Overfitting:** Non-parametric one-vs-rest isotonic regression creates step functions on small calibration sets (`~150–240` rows), mapping sparse upper-tail samples to `0.80–1.00`.

---

## 2. Walk-Forward Experiment Configuration (Pre-2026 Only)

Four chronological expanding walk-forward windows inside `2022-01-12` to `2025-12-26` (5-session purge before each evaluation window; total `n_eval = 441`):

| Window | Train Period | Calibration Period | Evaluation Period | Eval Sessions |
|---|---|---|---|---:|
| WF1 | `2022-01-12..2023-08-22` | `2023-08-23..2024-03-06` | `2024-03-15..2024-08-28` | 110 |
| WF2 | `2022-01-12..2023-12-21` | `2023-12-22..2024-08-21` | `2024-08-29..2025-02-03` | 110 |
| WF3 | `2022-01-12..2024-04-26` | `2024-04-29..2025-01-28` | `2025-02-04..2025-07-16` | 110 |
| WF4 | `2022-01-12..2024-08-27` | `2024-08-28..2025-07-09` | `2025-07-17..2025-12-26` | 111 |

**Calibration Methods Tested (Identical Underlying XGBoost Ensemble):**
- **Raw:** Uncalibrated ensemble `mean_probs`.
- **A. Isotonic (`isotonic`):** Existing one-vs-rest isotonic regression.
- **B. Multiclass Platt (`platt_multiclass`):** Multinomial `LogisticRegression(C=1.0)` on centered log-probabilities (logits).
- **C. Temperature Scaling (`temperature`):** Single scalar `T > 0` optimizing NLL (`softmax(logits / T)`).

---

## 3. Calibration Quality Metrics & Block-Bootstrap 95% CIs (`n = 441`, Block Size = 5)

| Method | Log Loss (95% Block CI) | Brier Score (95% Block CI) | ECE (95% Block CI) | Per-Class ECE (`SELL / HOLD / BUY`) |
|---|---|---|---|---|
| Raw (Uncalibrated) | 1.09793 `[1.047, 1.147]` | 0.66465 `[0.631, 0.698]` | 0.10251 `[0.041, 0.168]` | `0.11045 / 0.06160 / 0.05898` |
| A. Isotonic (Current) | 2.25726 `[1.794, 2.784]` | 0.77141 `[0.712, 0.843]` | 0.16769 `[0.126, 0.255]` | `0.22758 / 0.11775 / 0.15318` |
| B. Multiclass Platt | 1.21700 `[1.152, 1.289]` | 0.73694 `[0.696, 0.784]` | 0.17171 `[0.105, 0.250]` | `0.19709 / 0.06952 / 0.17850` |
| **C. Temperature Scaling** | **1.08500** `[1.065, 1.108]` | **0.65853** `[0.645, 0.674]` | **0.03827** `[0.012, 0.105]` | **`0.07031 / 0.05376 / 0.02973`** |

**Statistical Finding:** Temperature scaling achieves **non-overlapping 95% block-bootstrap CIs** against both Isotonic and Multiclass Platt on Log Loss (`1.085` vs `2.257` and `1.217`), Brier Score (`0.659` vs `0.771` and `0.737`), and ECE (`0.038` vs `0.168` and `0.172`).

### Confidence Bucket Accuracy (`n = 441`)

| Bucket | Raw (`n` / Acc% / FwdRet%) | Isotonic (`n` / Acc% / FwdRet%) | Platt Multiclass (`n` / Acc% / FwdRet%) | Temperature (`n` / Acc% / FwdRet%) |
|---|---|---|---|---|
| `0.40–0.50` | `247` / 36.03% / -0.378% | `107` / 45.79% / -0.197% | `160` / 35.00% / +0.201% | `140` / 35.71% / -0.210% |
| `0.50–0.60` | `90` / 42.22% / -0.334% | `149` / 40.27% / -0.009% | `196` / 31.12% / -0.520% | `6` / 66.67% / +1.546% |
| `0.60–0.70` | `45` / 46.67% / +0.413% | `86` / 26.74% / -0.762% | `33` / 33.33% / -1.230% | `0` / — |
| `0.70–0.80` | `7` / 85.71% / +0.425% | `29` / 31.03% / +0.434% | `3` / 66.67% / +1.289% | `0` / — |
| `0.80–1.00` | `0` / — | `20` / 50.00% / +0.565% | `0` / — | `0` / — |

- **0.80–1.00 Bucket:** Isotonic regression placed `20` predictions into `0.80–1.00` with only `50.0%` accuracy, and `86` into `0.60–0.70` with `26.74%` accuracy (`-0.762%` avg return). Temperature scaling eliminated all spurious `>0.60` tail predictions (`n=0` in `0.60–1.00`). Small-sample buckets (`n=6` or `n=7`) are noted as insufficient for strong claims.

### Reliability Diagram Table (`BUY` Class)

| Bin | Raw (`n` / Pred / Obs) | Isotonic (`n` / Pred / Obs) | Platt (`n` / Pred / Obs) | Temperature (`n` / Pred / Obs) |
|---|---|---|---|---|
| `0.0–0.2` | `10` / 0.185 / 0.100 | `57` / 0.129 / 0.474 | `37` / 0.171 / 0.487 | `0` / — |
| `0.2–0.4` | `236` / 0.331 / 0.352 | `212` / 0.323 / 0.335 | `235` / 0.304 / 0.404 | `358` / 0.350 / 0.363 |
| `0.4–0.6` | `173` / 0.466 / 0.358 | `112` / 0.474 / 0.357 | `133` / 0.504 / 0.256 | `83` / 0.442 / 0.361 |
| `0.6–0.8` | `22` / 0.657 / 0.636 | `55` / 0.681 / 0.309 | `36` / 0.650 / 0.361 | `0` / — |
| `0.8–1.0` | `0` / — | `5` / 0.865 / 1.000 | `0` / — | `0` / — |

---

## 4. Downstream Trading Impact (Identical Config & Thresholds)

| Method | Total Signals (`BUY/SELL/HOLD`) | Total Trades | Mean Window Net Ret | Mean Window MaxDD | Mean Win Rate | Mean Exposure |
|---|---|---:|---:|---:|---:|---:|
| Raw | `36 / 26 / 375` | 36 | -0.210% | 0.910% | 52.08% | 37.00% |
| A. Isotonic | `29 / 13 / 395` | 28 | -0.367% | 0.777% | 60.19% | 34.09% |
| B. Platt Multiclass | `30 / 11 / 396` | 29 | -0.760% | 0.960% | 32.25% | 30.00% |
| **C. Temperature** | `12 / 4 / 421` | **12** | -0.365% | **0.517%** | 37.50% | **12.73%** |

- Under the unchanged `base_confidence_threshold = 0.40`, Temperature Scaling reduces trade frequency (`12` vs `28` trades) and cuts mean MaxDD by 33% (`0.517%` vs `0.777%`), while mean net return is unchanged (`-0.365%` vs `-0.367%`).

---

## 5. Recommendation

- **Calibration Quality:** **Temperature Scaling (`"temperature"`)** is unambiguously the strongest calibration method (4.4× lower ECE, 2.1× lower log loss, non-overlapping 95% block-bootstrap CIs, zero sparse-tail overfitting).
- **Production Status:** Per Phase 14 rules, **existing production configuration (`"isotonic"`) is retained unchanged** for now because switching to `"temperature"` without recalibrating `base_confidence_threshold` (`0.40`) reduces trade count (`12` vs `28` trades) with nearly identical net return (`-0.365%` vs `-0.367%`). In a future authorized phase, `"temperature"` should be paired with a validation-tuned confidence threshold (e.g., `0.37–0.39`).
