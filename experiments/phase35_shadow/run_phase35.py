"""Phase 35 — Intrinsic Explainability + Shadow Evaluation (strictly experimental).

Compares on identical strict 3-way maturity-purged chronological splits (55/15/30):
1. Primary interpretable: L2 Logistic Regression (with intrinsic log-odds coefficients).
2. Additive GAM proxy: SplineTransformer + L2 Logistic Regression (sklearn native).
3. Baselines: ExtraTrees & XGBoost.
(interpret/EBM and pygam are not installed in this environment — documented honestly.)

Target: 5-day cost-aware `bin_margin` (gross > 0.37% RT cost + 0.50% safety margin).
Calibration: raw, temperature scaling, Platt scaling, isotonic (strictly on cal split).
Volatility: Ridge on C_vol_focused across 5, 10, 20 sessions.
Shadow log: immutable CSV recording timestamp, stock, feature snapshot, model name/version,
raw prob, calibrated prob, predicted signal, Ridge 5d vol forecast, and realized 5d outcome.
Zero production modifications.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.calibration import calibration_curve
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
import xgboost as xgb

from experiments.phase31_eda.run_eda_signal_audit import STOCKS
from experiments.phase34_refinement.run_phase34_refinement import _prepare_frame, _purged_3way_split
from src.backtesting.costs import estimate_round_trip_cost_pct
from src.features.feature_pipeline import FACTOR_COLUMNS

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "phase35_shadow"
PLOT_DIR = OUT_DIR / "plots"
SEED = 42
C_VOL = ["factor_volatility", "factor_market_regime", "cand_range_pct", "cand_vix_chg_5"]
B_MINUS_VP = [c for c in FACTOR_COLUMNS if c != "factor_volume_pressure"]


def _bin_ece(y_true: np.ndarray, p1: np.ndarray, n_bins: int = 10) -> float:
    conf = np.maximum(p1, 1.0 - p1)
    pred = (p1 >= 0.5).astype(int)
    acc = (pred == y_true).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    val = 0.0
    for b in range(n_bins):
        m = (conf >= edges[b]) & (conf <= edges[b + 1]) if b == n_bins - 1 else (conf >= edges[b]) & (conf < edges[b + 1])
        if np.any(m):
            val += (m.sum() / len(y_true)) * abs(acc[m].mean() - conf[m].mean())
    return float(val)


def _temp_fit_apply_bin(p_cal: np.ndarray, y_cal: np.ndarray, p_ev: np.ndarray) -> tuple[np.ndarray, float]:
    def _sig(p: np.ndarray, t: float) -> np.ndarray:
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1 - 1e-6)) / t
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))

    res = minimize_scalar(
        lambda t: log_loss(y_cal, np.column_stack([1 - _sig(p_cal, t), _sig(p_cal, t)]), labels=[0, 1]),
        bounds=(0.25, 10.0),
        method="bounded",
    )
    t_opt = float(res.x)
    return _sig(p_ev, t_opt), t_opt


def _platt_fit_apply_bin(p_cal: np.ndarray, y_cal: np.ndarray, p_ev: np.ndarray) -> np.ndarray:
    if len(np.unique(y_cal)) < 2:
        return p_ev
    z_cal = np.log(np.clip(p_cal, 1e-6, 1 - 1e-6) / np.clip(1 - p_cal, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    z_ev = np.log(np.clip(p_ev, 1e-6, 1 - 1e-6) / np.clip(1 - p_ev, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    lr = LogisticRegression(C=1.0, max_iter=500).fit(z_cal, y_cal)
    return lr.predict_proba(z_ev)[:, 1]


def _iso_fit_apply_bin(p_cal: np.ndarray, y_cal: np.ndarray, p_ev: np.ndarray) -> np.ndarray:
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_cal, y_cal.astype(float))
    return np.clip(iso.predict(p_ev), 1e-6, 1 - 1e-6)


def _build_models() -> dict[str, Any]:
    return {
        "LogReg_L2": Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.25, max_iter=1000, random_state=SEED)),
        ]),
        "GAM_Spline_LogReg": Pipeline([
            ("sc", StandardScaler()),
            ("sp", SplineTransformer(n_knots=4, degree=2, include_bias=False)),
            ("clf", LogisticRegression(C=0.15, max_iter=1000, random_state=SEED)),
        ]),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=150, max_depth=5, min_samples_leaf=10, random_state=SEED, n_jobs=1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=60, max_depth=2, learning_rate=0.04, subsample=0.75,
            colsample_bytree=0.75, reg_alpha=1.5, reg_lambda=4.0, random_state=SEED,
            eval_metric="logloss", verbosity=0,
        ),
    }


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
    plt.rcParams["axes.titlecolor"] = "#F8FAFC"

    rt_cost = float(estimate_round_trip_cost_pct())
    frames = {sym: _prepare_frame(p, rt_cost) for sym, p in STOCKS.items() if p.exists()}

    # --- 1. Directional / Cost-Aware 5d bin_margin Benchmark ---
    bench_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []
    coef_rows: list[dict[str, Any]] = []
    shadow_rows: list[dict[str, Any]] = []
    rel_cal_plot: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for sym, df in frames.items():
        sub = df[df["warmup_complete"].astype(bool) & df["bin_margin_5"].notna()].dropna(subset=B_MINUS_VP + C_VOL)
        tr, cal, ev = _purged_3way_split(sub, "mat_date_5")
        if len(tr) < 100 or len(cal) < 30 or len(ev) < 30:
            continue
        Xtr, ytr = tr[B_MINUS_VP].values, tr["bin_margin_5"].astype(int).values
        Xcal, ycal = cal[B_MINUS_VP].values, cal["bin_margin_5"].astype(int).values
        Xev, yev = ev[B_MINUS_VP].values, ev["bin_margin_5"].astype(int).values

        # Fit Ridge 5d vol strictly on train+cal (all matured before ev.index[0])
        tr_cal = pd.concat([tr, cal])
        ridge_vol = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=10.0))])
        ridge_vol.fit(tr_cal[C_VOL].values, tr_cal["fwd_rv_5"].values)
        vol_pred_ev = np.clip(ridge_vol.predict(ev[C_VOL].values), 0.01, 2.0)

        for mname, clf in _build_models().items():
            clf.fit(Xtr, ytr)
            p_cal = clf.predict_proba(Xcal)[:, 1]
            t0 = time.perf_counter()
            p_raw = clf.predict_proba(Xev)[:, 1]
            inf_ms = (time.perf_counter() - t0) * 1000.0
            yhat = (p_raw >= 0.50).astype(int)

            bench_rows.append({
                "stock": sym, "model": mname, "n_eval": len(ev),
                "bal_acc": round(float(balanced_accuracy_score(yev, yhat)), 4),
                "macro_f1": round(float(f1_score(yev, yhat, average="macro", zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(yev, p_raw)), 4) if len(np.unique(yev)) > 1 else 0.5,
                "precision": round(float(precision_score(yev, yhat, zero_division=0)), 4),
                "recall": round(float(recall_score(yev, yhat, zero_division=0)), 4),
                "log_loss": round(float(log_loss(yev, np.column_stack([1 - p_raw, p_raw]), labels=[0, 1])), 4),
                "brier": round(float(brier_score_loss(yev, p_raw)), 4),
                "ece": round(_bin_ece(yev, p_raw), 4),
                "inf_ms": round(inf_ms, 2),
            })

            if mname == "LogReg_L2":
                # Intrinsic coefficients (standardized log-odds)
                coefs = clf.named_steps["clf"].coef_[0]
                for fname, cval in zip(B_MINUS_VP, coefs):
                    coef_rows.append({"stock": sym, "feature": fname, "std_coef": round(float(cval), 4)})

                # Calibration comparison strictly on cal split
                p_temp, t_opt = _temp_fit_apply_bin(p_cal, ycal, p_raw)
                p_platt = _platt_fit_apply_bin(p_cal, ycal, p_raw)
                p_iso = _iso_fit_apply_bin(p_cal, ycal, p_raw)
                for cname, pr in [("raw", p_raw), ("temperature", p_temp), ("platt", p_platt), ("isotonic", p_iso)]:
                    cal_rows.append({
                        "stock": sym, "method": cname,
                        "temp_opt": round(t_opt, 3) if cname == "temperature" else None,
                        "log_loss": float(log_loss(yev, np.column_stack([1 - pr, pr]), labels=[0, 1])),
                        "brier": float(brier_score_loss(yev, pr)),
                        "ece": _bin_ece(yev, pr),
                    })
                if sym == "RELIANCE.NS":
                    rel_cal_plot = {"raw": (yev, p_raw), "temperature": (yev, p_temp), "platt": (yev, p_platt), "isotonic": (yev, p_iso)}

                # Record shadow evaluation log (RELIANCE.NS + all 5 stocks)
                for idx_i, dt in enumerate(ev.index):
                    row = ev.loc[dt]
                    shadow_rows.append({
                        "timestamp": dt.strftime("%Y-%m-%d"),
                        "stock": sym,
                        "mode": "HISTORICAL_REPLAY_NOT_LIVE",
                        "model_name": "LogReg_L2_bin_margin_5d",
                        "model_version": "p35_shadow_v1",
                        "factor_trend": round(float(row["factor_trend"]), 4),
                        "factor_momentum": round(float(row["factor_momentum"]), 4),
                        "factor_volatility": round(float(row["factor_volatility"]), 4),
                        "factor_market_regime": round(float(row["factor_market_regime"]), 4),
                        "raw_prob_margin": round(float(p_raw[idx_i]), 4),
                        "cal_prob_temp": round(float(p_temp[idx_i]), 4),
                        "pred_signal": "TAKE" if p_temp[idx_i] >= 0.50 else "SKIP",
                        "ridge_5d_vol_forecast": round(float(vol_pred_ev[idx_i]), 4),
                        "realized_5d_net_ret": round(float(row["fwd_net_5"]), 5) if np.isfinite(row["fwd_net_5"]) else "",
                        "realized_5d_margin_hit": int(yev[idx_i]),
                    })

    # --- 2. Ridge Volatility Evaluation (5, 10, 20d, C_vol_focused) ---
    vol_rows: list[dict[str, Any]] = []
    for h in [5, 10, 20]:
        tcol, mcol = f"fwd_rv_{h}", f"mat_date_{h}"
        for sym, df in frames.items():
            sub = df[df["warmup_complete"].astype(bool) & df[tcol].notna()].dropna(subset=C_VOL)
            tr, cal, ev = _purged_3way_split(sub, mcol)
            tr_cal = pd.concat([tr, cal])
            reg = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=10.0))])
            reg.fit(tr_cal[C_VOL].values, tr_cal[tcol].values)
            pr = np.clip(reg.predict(ev[C_VOL].values), 0.0, None)
            yv = ev[tcol].values
            sp = spearmanr(pr, yv)[0] if np.std(pr) > 0 else 0.0
            vol_rows.append({
                "horizon": h, "stock": sym,
                "mae": mean_absolute_error(yv, pr),
                "rmse": np.sqrt(mean_squared_error(yv, pr)),
                "r2": r2_score(yv, pr),
                "spearman": sp,
            })

    agg_bench = pd.DataFrame(bench_rows).groupby("model")[["bal_acc", "macro_f1", "roc_auc", "precision", "recall", "log_loss", "brier", "ece", "inf_ms"]].mean().round(4).reset_index()
    agg_cal = pd.DataFrame(cal_rows).groupby("method")[["log_loss", "brier", "ece"]].mean().round(4).reset_index()
    agg_coef = pd.DataFrame(coef_rows).groupby("feature")["std_coef"].agg(["mean", "std"]).round(4).reset_index()
    agg_vol = pd.DataFrame(vol_rows).groupby("horizon")[["mae", "rmse", "r2", "spearman"]].mean().round(4).reset_index()

    # Save shadow log
    pd.DataFrame(shadow_rows).to_csv(OUT_DIR / "shadow_predictions_log.csv", index=False)

    # Save reliability diagram + intrinsic coefficient bar plot
    if rel_cal_plot:
        fig, ax = plt.subplots(figsize=(6.8, 5.0))
        _style_ax(ax)
        ax.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", label="Perfectly Calibrated")
        for m, clr in [("raw", "#3B82F6"), ("temperature", "#10B981"), ("platt", "#8B5CF6"), ("isotonic", "#F59E0B")]:
            yt, yp = rel_cal_plot[m]
            prob_true, prob_pred = calibration_curve(yt, yp, n_bins=6, strategy="quantile")
            ax.plot(prob_pred, prob_true, marker="o", label=m, color=clr, linewidth=2)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Observed Frequency")
        ax.set_title("Phase 35 — Reliability Diagram (RELIANCE.NS LogReg 5d bin_margin)", fontsize=10.5, fontweight="bold")
        ax.legend(facecolor="#0F172B", edgecolor="#334155")
        fig.tight_layout(); fig.savefig(PLOT_DIR / "01_reliability_diagram.png", dpi=140, facecolor="#070D1B"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    _style_ax(ax)
    clrs = ["#10B981" if v >= 0 else "#EF4444" for v in agg_coef["mean"]]
    ax.barh(agg_coef["feature"], agg_coef["mean"], xerr=agg_coef["std"], color=clrs, capsize=4)
    ax.axvline(0, color="#94A3B8", linestyle="--")
    ax.set_title("Phase 35 — Intrinsic LogReg Standardized Coefficients (5-Stock Mean ± SD)", fontsize=10.5, fontweight="bold")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "02_logreg_intrinsic_coefs.png", dpi=140, facecolor="#070D1B"); plt.close(fig)

    results = {
        "ebm_installed": False,
        "pygam_installed": False,
        "gam_proxy": "sklearn SplineTransformer + LogisticRegression",
        "benchmark_mean": agg_bench.to_dict(orient="records"),
        "calibration_mean": agg_cal.to_dict(orient="records"),
        "intrinsic_coefs_mean": agg_coef.to_dict(orient="records"),
        "ridge_vol_mean": agg_vol.to_dict(orient="records"),
        "shadow_log_rows": len(shadow_rows),
    }
    (OUT_DIR / "phase35_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== BENCHMARK MEAN (5d bin_margin, B_minus_vp, 5 Stocks) ===")
    print(agg_bench.to_string(index=False))
    print("\n=== CALIBRATION MEAN (LogReg_L2, 5 Stocks) ===")
    print(agg_cal.to_string(index=False))
    print("\n=== INTRINSIC LOGREG COEFFICIENTS (5 Stocks) ===")
    print(agg_coef.to_string(index=False))
    print("\n=== RIDGE VOLATILITY (C_vol_focused, 5 Stocks) ===")
    print(agg_vol.to_string(index=False))
    print(f"\nShadow log rows saved: {len(shadow_rows)}")


if __name__ == "__main__":
    main()
