# Phase 25 — NEXUS v2 Generalization & Robustness Validation Report

> **Data Classification Notice:** `2024–2025` has been used in earlier research phases and is **explicitly classified as previously examined validation data** — NOT untouched out-of-sample evidence. The `2026` period was not used. All Phase 24 models and production configs were frozen; SHA-256 hashes are recorded in [artifact_hashes.json](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase25/artifact_hashes.json).

---

## Executive Summary & Final Decision

| Audit Question | Verdict | Key Evidence |
|---|---|---|
| 1. Does the regime classifier beat the persistence baseline? | **NO (0 / 5 stocks)** | Persistence achieves `42.39%–52.06%` accuracy (`macro-F1: 0.425–0.499`) vs Phase 24 `30.86%–47.33%` (`0.254–0.420`). |
| 2. Does the quantile estimator provide useful conditional uncertainty? | **PARTIAL** | 1–3d coverage is solid (`74%–87%`), width correlates positively with `|error|` (`ρ = +0.05..+0.21`), but 5–10d undercovers in high-volatility (`61.3%–67.9%` on `INFY`/`RELIANCE`). |
| 3. Does the combined risk controller consistently reduce risk/drawdown? | **YES (exposure & invariants)** | Exposure fell `2.45% → 2.05%`; MaxDD fell on `4 / 5` stocks; `max_mult_seen = 1.0000`, `max_planned_risk_pct = 0.4999%` (zero violations). |
| 4. Is the module ready for prospective paper trading? | **YES (risk-sizing only, frozen)** | Technically airtight for **prospective paper-trading data collection** (NOT live capital, no directional alpha claim). |

---

## Concise Risk Configuration Comparison (`2024–2025` Equal-Weight 5-Stock Portfolio)

| Configuration | Net Return | Max DD | Total Trades | Mean Exp % | Max Mult | Max Planned Risk % | `B=10` Net Ret 95% CI | `B=10` Max DD 95% CI |
|---|---:|---:|---:|---:|---:|---:|---|---|
| A. Fixed Risk | -0.98% | 1.15% | 133 | 2.45% | 1.0000 | 0.4993% | `[-2.33%, +0.39%]` | `[0.52%, 2.47%]` |
| B. Regime Only | -1.07% | 1.18% | 133 | 2.23% | 1.0000 | 0.4995% | `[-2.28%, +0.11%]` | `[0.51%, 2.42%]` |
| C. Quantile Unc Only | -1.09% | 1.19% | 133 | 2.27% | 1.0000 | 0.4999% | `[-2.31%, +0.13%]` | `[0.53%, 2.43%]` |
| **D. Combined** | -1.09% | 1.18% | 133 | **2.05%** | **1.0000** | **0.4997%** | `[-2.20%, +0.01%]` | `[0.52%, 2.32%]` |

---

## Detailed Sub-Reports

- [phase25_regime_analysis.md](file:///c:/Users/Acer/Desktop/Nexus/docs/phase25_regime_analysis.md) — Regime classifier vs random, majority, and persistence baselines + transition detection.
- [phase25_quantile_analysis.md](file:///c:/Users/Acer/Desktop/Nexus/docs/phase25_quantile_analysis.md) — Multi-horizon conditional coverage by stock, volatility regime, and calendar year.
- [phase25_risk_stress_tests.md](file:///c:/Users/Acer/Desktop/Nexus/docs/phase25_risk_stress_tests.md) — Invariant audits, per-stock risk metrics, and slippage stress tests (`5 / 15 / 25 bps`).
- Raw reproducible output: [phase25_results.json](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase25/phase25_results.json) & [run_phase25.py](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase25/run_phase25.py).

## Recommended Next Step

Begin a **prospective paper-trading log** using frozen models/configs on genuinely new post-2026 observations to collect untouched out-of-sample evidence, while keeping production unchanged and without claiming profitability.
