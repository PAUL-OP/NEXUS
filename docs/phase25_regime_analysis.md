# Phase 25 — Regime Classifier Validation Analysis

> **Evaluation Data:** `2024–2025` (**previously examined validation data**, `486` sessions per stock).

## Baseline Comparison (Accuracy / Balanced Accuracy / Macro-F1)

| Stock | Random | Majority (`low_vol`) | **Persistence (Predict Current)** | Phase 24 Classifier | Beats Persistence? |
|---|---|---|---|---|---|
| `RELIANCE.NS` | `18.52% / 18.44% / 0.184` | `17.70% / 20.00% / 0.060` | **`42.39% / 44.04% / 0.444`** | `30.86% / 32.94% / 0.254` | **NO** |
| `HDFCBANK.NS` | `22.84% / 23.15% / 0.227` | `25.31% / 20.00% / 0.081` | **`51.44% / 49.64% / 0.496`** | `42.59% / 41.01% / 0.356` | **NO** |
| `INFY.NS` | `19.96% / 20.31% / 0.198` | `12.35% / 20.00% / 0.044` | **`46.09% / 44.74% / 0.449`** | `42.59% / 42.80% / 0.340` | **NO** |
| `TCS.NS` | `17.08% / 17.30% / 0.169` | `17.49% / 20.00% / 0.060` | **`45.68% / 42.38% / 0.425`** | `37.65% / 37.04% / 0.337` | **NO** |
| `ICICIBANK.NS` | `18.93% / 19.17% / 0.188` | `26.95% / 20.00% / 0.085` | **`52.06% / 49.76% / 0.499`** | `47.33% / 45.02% / 0.420` | **NO** |

## Transition Detection (`regime(t+5) != regime(t)`)

| Stock | Actual Trans % | Pred Trans % | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| `RELIANCE.NS` | 57.61% | 65.84% | 0.6750 | 0.7714 | 0.7200 |
| `HDFCBANK.NS` | 48.56% | 58.44% | 0.6373 | 0.7669 | 0.6962 |
| `INFY.NS` | 53.91% | 53.29% | 0.6641 | 0.6565 | 0.6603 |
| `TCS.NS` | 54.32% | 62.96% | 0.6601 | 0.7652 | 0.7088 |
| `ICICIBANK.NS` | 47.94% | 50.62% | 0.6585 | 0.6953 | 0.6764 |

## Key Finding

While the Phase 24 classifier strongly beats random and majority-class baselines, it **underperforms the simple causal persistence baseline on 5 / 5 stocks**. Any future regime-risk layer should either use the current volatility regime directly (persistence) or predict binary *transition probability* rather than full 5-class regime labels.
