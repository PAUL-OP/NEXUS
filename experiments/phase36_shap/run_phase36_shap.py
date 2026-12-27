"""Phase 36 — SHAP Explainability (strictly post-hoc, zero production modifications).

Explains RAW model outputs (NOT calibrated probabilities, decision-engine rules, or risk locks):
1. XGBoost (3-class SELL=0, HOLD=1, BUY=2, A_orig5) via TreeExplainer.
2. ExtraTrees (3-class SELL=0, HOLD=1, BUY=2, A_orig5) via TreeExplainer.
3. L2 Logistic Regression (standardized log-odds, 3-class, A_orig5) via LinearExplainer.
Compares global SHAP importance with Logistic Regression standardized coefficients,
runs additivity consistency checks, and saves global/local/dependence plots.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import shap
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from experiments.phase34_refinement.run_phase34_refinement import _prepare_frame, _purged_3way_split
from src.backtesting.costs import estimate_round_trip_cost_pct
from src.features.feature_pipeline import FACTOR_COLUMNS

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "phase36_shap"
PLOT_DIR = OUT_DIR / "plots"
SEED = 42
CLASS_NAMES = ["SELL", "HOLD", "BUY"]


def normalize_shap_multiclass(vals: Any, n_samples: int, n_features: int, n_classes: int = 3) -> np.ndarray:
    """Normalize SHAP output to canonical shape (n_samples, n_features, n_classes)."""
    if isinstance(vals, list):
        arr = np.stack([np.asarray(v, dtype=float) for v in vals], axis=-1)
    else:
        arr = np.asarray(vals, dtype=float)
        if arr.ndim == 2:
            arr = arr[:, :, np.newaxis]
        elif arr.ndim == 3 and arr.shape[0] == n_classes and arr.shape[1] == n_samples:
            arr = np.transpose(arr, (1, 2, 0))
    assert arr.shape == (n_samples, n_features, n_classes), f"Unexpected SHAP shape: {arr.shape}"
    return arr


def _mean_abs_by_class(shap_3d: np.ndarray, fcols: list[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for ci, cname in enumerate(CLASS_NAMES):
        vals = np.mean(np.abs(shap_3d[:, :, ci]), axis=0)
        out[cname] = {f: round(float(v), 5) for f, v in zip(fcols, vals)}
    return out


def _top_feature(d: dict[str, float]) -> str:
    return max(d.items(), key=lambda kv: kv[1])[0]


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#0F172B")
    ax.tick_params(colors="#CBD5E1", labelsize=8.5)
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(color="#1E293B", linewidth=0.6, alpha=0.8)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["figure.facecolor"] = "#070D1B"
    plt.rcParams["text.color"] = "#E6EDF7"
    plt.rcParams["axes.labelcolor"] = "#CBD5E1"
    ax_title_color = "#F8FAFC"
    plt.rcParams["axes.titlecolor"] = ax_title_color

    rt_cost = float(estimate_round_trip_cost_pct())
    rel_path = ROOT / "data" / "processed" / "features.csv"
    df = _prepare_frame(rel_path, rt_cost)
    sub = df[df["warmup_complete"].astype(bool) & df["dir_cls_5"].notna()].dropna(subset=FACTOR_COLUMNS)
    tr, cal, ev = _purged_3way_split(sub, "mat_date_5")
    tr_full = pd.concat([tr, cal])

    Xtr = tr_full[FACTOR_COLUMNS].values
    ytr = tr_full["dir_cls_5"].astype(int).values
    Xev = ev[FACTOR_COLUMNS].values
    n_ev, n_f = Xev.shape

    # 1. XGBoost (raw margin output via TreeExplainer)
    xgb_clf = xgb.XGBClassifier(
        n_estimators=80, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.5, random_state=SEED,
        eval_metric="mlogloss", verbosity=0,
    ).fit(Xtr, ytr)
    xgb_exp = shap.TreeExplainer(xgb_clf)
    xgb_shap = normalize_shap_multiclass(xgb_exp.shap_values(Xev), n_ev, n_f, 3)
    xgb_base = np.asarray(xgb_exp.expected_value, dtype=float).ravel()
    xgb_margin = xgb_clf.predict(Xev, output_margin=True)
    xgb_add_err = float(np.max(np.abs((xgb_base[None, :] + xgb_shap.sum(axis=1)) - xgb_margin)))

    # 2. ExtraTrees (raw probability output via TreeExplainer)
    et_clf = ExtraTreesClassifier(
        n_estimators=150, max_depth=5, min_samples_leaf=10, random_state=SEED, n_jobs=1,
    ).fit(Xtr, ytr)
    et_exp = shap.TreeExplainer(et_clf)
    et_shap = normalize_shap_multiclass(et_exp.shap_values(Xev), n_ev, n_f, 3)
    et_base = np.asarray(et_exp.expected_value, dtype=float).ravel()
    et_probs = et_clf.predict_proba(Xev)
    et_add_err = float(np.max(np.abs((et_base[None, :] + et_shap.sum(axis=1)) - et_probs)))

    # 3. L2 Logistic Regression (standardized log-odds via LinearExplainer)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xev_s = scaler.transform(Xev)
    lr_clf = LogisticRegression(C=0.25, max_iter=1000, random_state=SEED).fit(Xtr_s, ytr)
    lr_exp = shap.LinearExplainer(lr_clf, Xtr_s)
    lr_shap = normalize_shap_multiclass(lr_exp.shap_values(Xev_s), n_ev, n_f, 3)
    lr_base = np.asarray(lr_exp.expected_value, dtype=float).ravel()
    lr_dec = lr_clf.decision_function(Xev_s)
    lr_add_err = float(np.max(np.abs((lr_base[None, :] + lr_shap.sum(axis=1)) - lr_dec)))

    xgb_imp = _mean_abs_by_class(xgb_shap, FACTOR_COLUMNS)
    et_imp = _mean_abs_by_class(et_shap, FACTOR_COLUMNS)
    lr_imp = _mean_abs_by_class(lr_shap, FACTOR_COLUMNS)

    # Compare global BUY-class SHAP importance vs |LogReg standardized coefs| (BUY = class 2)
    lr_abs_coef = np.abs(lr_clf.coef_[2])
    xgb_buy_arr = np.array([xgb_imp["BUY"][f] for f in FACTOR_COLUMNS])
    et_buy_arr = np.array([et_imp["BUY"][f] for f in FACTOR_COLUMNS])
    lr_buy_arr = np.array([lr_imp["BUY"][f] for f in FACTOR_COLUMNS])

    rho_xgb_lr = float(spearmanr(xgb_buy_arr, lr_abs_coef)[0])
    rho_et_lr = float(spearmanr(et_buy_arr, lr_abs_coef)[0])
    rho_lr_shap_coef = float(spearmanr(lr_buy_arr, lr_abs_coef)[0])

    # Local explanation for most recent evaluation session
    last_dt = ev.index[-1].strftime("%Y-%m-%d")
    local_xgb_buy = {f: round(float(xgb_shap[-1, fi, 2]), 5) for fi, f in enumerate(FACTOR_COLUMNS)}
    local_lr_buy = {f: round(float(lr_shap[-1, fi, 2]), 5) for fi, f in enumerate(FACTOR_COLUMNS)}

    # --- Plots ---
    # 1. Global mean |SHAP| comparison (BUY class across 3 models)
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    _style_ax(ax)
    x = np.arange(len(FACTOR_COLUMNS))
    w = 0.26
    ax.bar(x - w, xgb_buy_arr / max(xgb_buy_arr.sum(), 1e-9), width=w, label="XGBoost (raw margin)", color="#3B82F6")
    ax.bar(x, et_buy_arr / max(et_buy_arr.sum(), 1e-9), width=w, label="ExtraTrees (raw prob)", color="#8B5CF6")
    ax.bar(x + w, lr_buy_arr / max(lr_buy_arr.sum(), 1e-9), width=w, label="LogReg (log-odds)", color="#10B981")
    ax.set_xticks(x, [c.replace("factor_", "") for c in FACTOR_COLUMNS], rotation=15)
    ax.set_ylabel("Normalized Mean |SHAP| Share")
    ax.set_title("Phase 36 — Global BUY-Class SHAP Importance Share (RELIANCE.NS)", fontsize=11, fontweight="bold")
    ax.legend(facecolor="#0F172B", edgecolor="#334155")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "01_global_shap_buy_comparison.png", dpi=140, facecolor="#070D1B"); plt.close(fig)

    # 2. Local waterfall-style horizontal bar (last eval date, XGBoost BUY raw margin)
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    _style_ax(ax)
    lv = np.array([local_xgb_buy[f] for f in FACTOR_COLUMNS])
    clrs = ["#10B981" if v >= 0 else "#EF4444" for v in lv]
    ax.barh([c.replace("factor_", "") for c in FACTOR_COLUMNS], lv, color=clrs)
    ax.axvline(0, color="#94A3B8", linestyle="--")
    ax.set_title(f"Local XGBoost BUY Raw-Margin SHAP — {last_dt} (RELIANCE.NS)", fontsize=10.5, fontweight="bold")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "02_local_xgb_buy_last_session.png", dpi=140, facecolor="#070D1B"); plt.close(fig)

    # 3. Dependence plot (top BUY feature for XGBoost)
    top_f = _top_feature(xgb_imp["BUY"])
    tfi = FACTOR_COLUMNS.index(top_f)
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    _style_ax(ax)
    ax.scatter(Xev[:, tfi], xgb_shap[:, tfi, 2], c=xgb_shap[:, tfi, 2], cmap="coolwarm", s=18, alpha=0.82)
    ax.axhline(0, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax.set_xlabel(f"{top_f} (raw day-T value)")
    ax.set_ylabel("SHAP Value (XGBoost BUY raw margin)")
    ax.set_title(f"SHAP Dependence — {top_f} vs BUY Raw Margin (RELIANCE.NS)", fontsize=10.5, fontweight="bold")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "03_xgb_buy_dependence_top_feature.png", dpi=140, facecolor="#070D1B"); plt.close(fig)

    results = {
        "shap_version": shap.__version__,
        "dataset": "RELIANCE.NS (strict 3-way maturity-purged split)",
        "n_train_cal": int(len(tr_full)),
        "n_eval": int(n_ev),
        "last_eval_date": last_dt,
        "additivity_max_abs_err": {
            "xgboost_raw_margin": round(xgb_add_err, 6),
            "extratrees_raw_prob": round(et_add_err, 6),
            "logreg_std_log_odds": round(lr_add_err, 6),
        },
        "global_importance": {"XGBoost": xgb_imp, "ExtraTrees": et_imp, "LogReg": lr_imp},
        "top_features_by_class": {
            m: {c: _top_feature(d[c]) for c in CLASS_NAMES}
            for m, d in [("XGBoost", xgb_imp), ("ExtraTrees", et_imp), ("LogReg", lr_imp)]
        },
        "spearman_vs_logreg_abs_coef_buy": {
            "XGBoost_vs_LogRegCoef": round(rho_xgb_lr, 4),
            "ExtraTrees_vs_LogRegCoef": round(rho_et_lr, 4),
            "LogRegSHAP_vs_LogRegCoef": round(rho_lr_shap_coef, 4),
        },
        "local_last_session_buy": {"XGBoost_raw_margin": local_xgb_buy, "LogReg_log_odds": local_lr_buy},
    }
    (OUT_DIR / "phase36_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
