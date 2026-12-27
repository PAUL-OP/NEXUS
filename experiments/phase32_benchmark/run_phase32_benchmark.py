"""Phase 32 — Multi-Objective ML Model Benchmarking (strictly experimental, zero production edits).

Evaluates three independent prediction tasks across all 5 NSE stocks using strict
maturity-purged chronological splits (no random splits, no production changes):
- Task A: Directional 3-class (SELL=0, HOLD=1, BUY=2) over 5 sessions.
- Task B: Forward realized volatility regression (1, 3, 5, 10 sessions) vs persistence/mean baselines.
- Task C: Cost-aware binary trade quality (5-session net return > 0 after 0.37% RT cost).
Plus controlled feature ablations (F_A through F_G).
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
from scipy.stats import spearmanr
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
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
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from experiments.phase31_eda.run_eda_signal_audit import STOCKS, compute_candidate_features
from src.backtesting.costs import estimate_round_trip_cost_pct
from src.features.feature_pipeline import FACTOR_COLUMNS
from src.labels.target_generator import generate_forward_labels

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "phase32_benchmark"
PLOT_DIR = OUT_DIR / "plots"
SEED = 42


def _multiclass_brier(y_true: np.ndarray, probs: np.ndarray, n_classes: int = 3) -> float:
    oh = np.eye(n_classes)[y_true.astype(int)]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def _purged_split(df: pd.DataFrame, maturity_col: str | None = "label_maturity_date") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strict chronological 70% train / 30% eval split with label-maturity purge."""
    s = df.sort_index()
    cut = int(len(s) * 0.70)
    eval_df = s.iloc[cut:].copy()
    if eval_df.empty:
        return s.iloc[:0], eval_df
    eval_start = eval_df.index[0]
    tr_pool = s.iloc[:cut].copy()
    if maturity_col and maturity_col in tr_pool.columns:
        mat = pd.to_datetime(tr_pool[maturity_col])
        train_df = tr_pool[mat < eval_start].copy()
    else:
        train_df = tr_pool.iloc[:-7].copy()
    return train_df, eval_df


def _simulate_non_overlapping_trades(
    eval_df: pd.DataFrame,
    probs: np.ndarray,
    net_ret_col: str = "fwd_net_5",
    threshold: float = 0.50,
    horizon: int = 5,
) -> dict[str, Any]:
    """Simple causal non-overlapping trade simulator for Task C evaluation."""
    eq = 1.0
    peak = 1.0
    max_dd = 0.0
    trade_rets: list[float] = []
    i = 0
    n = len(eval_df)
    while i < n:
        if probs[i] >= threshold:
            r = float(eval_df[net_ret_col].iloc[i])
            if np.isfinite(r):
                trade_rets.append(r)
                eq *= 1.0 + r
                peak = max(peak, eq)
                max_dd = max(max_dd, (peak - eq) / peak)
                i += horizon
                continue
        i += 1
    if not trade_rets:
        return {"trades": 0, "total_net_pct": 0.0, "avg_net_pct": 0.0, "max_dd_pct": 0.0, "profit_factor": 0.0, "win_rate_pct": 0.0}
    arr = np.asarray(trade_rets)
    wins = arr[arr > 0].sum()
    losses = abs(arr[arr < 0].sum())
    pf = float(wins / losses) if losses > 0 else (99.9 if wins > 0 else 0.0)
    return {
        "trades": int(len(arr)),
        "total_net_pct": round(float((eq - 1.0) * 100.0), 2),
        "avg_net_pct": round(float(arr.mean() * 100.0), 3),
        "max_dd_pct": round(float(max_dd * 100.0), 2),
        "profit_factor": round(pf, 3),
        "win_rate_pct": round(float((arr > 0).mean() * 100.0), 2),
    }


def _build_classifiers() -> dict[str, Any]:
    return {
        "XGBoost": xgb.XGBClassifier(
            n_estimators=80, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.5, random_state=SEED,
            eval_metric="mlogloss", verbosity=0,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=150, max_depth=5, min_samples_leaf=8, random_state=SEED, n_jobs=1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=150, max_depth=5, min_samples_leaf=8, random_state=SEED, n_jobs=1,
        ),
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)),
        ]),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=80, max_depth=3, learning_rate=0.05, min_samples_leaf=20, random_state=SEED,
        ),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.5, max_iter=400, early_stopping=True, random_state=SEED)),
        ]),
    }


def _build_regressors() -> dict[str, Any]:
    return {
        "Ridge": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0))]),
        "RandomForestReg": RandomForestRegressor(n_estimators=150, max_depth=5, min_samples_leaf=8, random_state=SEED, n_jobs=1),
        "GradientBoostingReg": GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=SEED),
        "HistGradientBoostingReg": HistGradientBoostingRegressor(max_iter=80, max_depth=3, learning_rate=0.05, min_samples_leaf=20, random_state=SEED),
        "XGBRegressor": xgb.XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.5, random_state=SEED, verbosity=0),
    }


def _prepare_stock_frame(path: Path, rt_cost: float) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="Date", parse_dates=True).sort_index()
    cands = compute_candidate_features(df)
    out = pd.concat([df, cands], axis=1)
    out = generate_forward_labels(out, round_trip_cost_pct=rt_cost)
    op = out["Adj Open"] if "Adj Open" in out.columns else out["Open"]
    cl = out["Adj Close"] if "Adj Close" in out.columns else out["Close"]
    ret = cl.pct_change()
    out["hist_rv_20"] = ret.rolling(20, min_periods=10).std() * np.sqrt(252)
    out["fwd_net_5"] = (op.shift(-6) / op.shift(-1)) - 1.0 - rt_cost
    out["bin_net_pos_5"] = np.where(out["fwd_net_5"].notna(), (out["fwd_net_5"] > 0).astype(float), np.nan)
    for h in [1, 3, 5, 10]:
        if h == 1:
            out["fwd_rv_1"] = ret.shift(-1).abs() * np.sqrt(252)
        else:
            out[f"fwd_rv_{h}"] = ret.shift(-1).rolling(h).std().shift(-(h - 1)) * np.sqrt(252)
    return out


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
    frames: dict[str, pd.DataFrame] = {}
    for sym, path in STOCKS.items():
        if path.exists():
            frames[sym] = _prepare_stock_frame(path, rt_cost)

    feature_sets = {
        "F_A_base5": list(FACTOR_COLUMNS),
        "F_B_plus_nifty_rs20": list(FACTOR_COLUMNS) + ["cand_nifty_rs_20"],
        "F_C_plus_range_pct": list(FACTOR_COLUMNS) + ["cand_range_pct"],
        "F_D_plus_vix_chg5": list(FACTOR_COLUMNS) + ["cand_vix_chg_5"],
        "F_E_plus_all3": list(FACTOR_COLUMNS) + ["cand_nifty_rs_20", "cand_range_pct", "cand_vix_chg_5"],
        "F_F_minus_vol_press": [c for c in FACTOR_COLUMNS if c != "factor_volume_pressure"],
        "F_G_vol_focused": ["factor_volatility", "factor_market_regime", "cand_range_pct", "cand_vix_chg_5"],
    }

    # --- Task A: Directional 3-Class (F_A_base5) ---
    task_a_rows: list[dict[str, Any]] = []
    for sym, df in frames.items():
        sub = df[df["warmup_complete"].astype(bool) & df["target"].notna()].dropna(subset=FACTOR_COLUMNS)
        tr, ev = _purged_split(sub)
        Xtr, ytr = tr[FACTOR_COLUMNS].values, tr["target"].astype(int).values
        Xev, yev = ev[FACTOR_COLUMNS].values, ev["target"].astype(int).values
        for name, clf in _build_classifiers().items():
            t0 = time.perf_counter()
            clf.fit(Xtr, ytr)
            fit_ms = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            probs = clf.predict_proba(Xev)
            inf_ms = (time.perf_counter() - t1) * 1000.0
            preds = np.argmax(probs, axis=1)
            task_a_rows.append({
                "stock": sym, "model": name, "n_train": len(tr), "n_eval": len(ev),
                "bal_acc": round(float(balanced_accuracy_score(yev, preds)), 4),
                "macro_f1": round(float(f1_score(yev, preds, average="macro", zero_division=0)), 4),
                "log_loss": round(float(log_loss(yev, probs, labels=[0, 1, 2])), 4),
                "brier": round(_multiclass_brier(yev, probs, 3), 4),
                "fit_ms": round(fit_ms, 1), "inf_ms": round(inf_ms, 2),
            })

    # --- Task B: Forward 5d Realized Volatility Regression (F_A_base5) ---
    task_b_rows: list[dict[str, Any]] = []
    vol_cols = list(FACTOR_COLUMNS) + ["hist_rv_20"]
    for sym, df in frames.items():
        sub = df[df["warmup_complete"].astype(bool) & df["fwd_rv_5"].notna()].dropna(subset=vol_cols)
        tr, ev = _purged_split(sub, maturity_col="label_maturity_date")
        Xtr, ytr = tr[FACTOR_COLUMNS].values, tr["fwd_rv_5"].values
        Xev, yev = ev[FACTOR_COLUMNS].values, ev["fwd_rv_5"].values

        # Baselines
        for bname, pred_b in [
            ("Baseline_TrainMean", np.full_like(yev, ytr.mean())),
            ("Baseline_HistRV20", ev["hist_rv_20"].values),
        ]:
            sp = spearmanr(pred_b, yev)[0] if np.std(pred_b) > 0 else 0.0
            task_b_rows.append({
                "stock": sym, "model": bname, "n_train": len(tr), "n_eval": len(ev),
                "mae": round(float(mean_absolute_error(yev, pred_b)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(yev, pred_b))), 4),
                "r2": round(float(r2_score(yev, pred_b)), 4),
                "spearman": round(float(sp), 4), "fit_ms": 0.0,
            })

        for name, reg in _build_regressors().items():
            t0 = time.perf_counter()
            reg.fit(Xtr, ytr)
            fit_ms = (time.perf_counter() - t0) * 1000.0
            pred = np.clip(reg.predict(Xev), 0.0, None)
            sp = spearmanr(pred, yev)[0] if np.std(pred) > 0 else 0.0
            task_b_rows.append({
                "stock": sym, "model": name, "n_train": len(tr), "n_eval": len(ev),
                "mae": round(float(mean_absolute_error(yev, pred)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(yev, pred))), 4),
                "r2": round(float(r2_score(yev, pred)), 4),
                "spearman": round(float(sp), 4), "fit_ms": round(fit_ms, 1),
            })

    # --- Task C: Cost-Aware Binary Trade Quality (P(5d net return > 0)) ---
    task_c_rows: list[dict[str, Any]] = []
    for sym, df in frames.items():
        sub = df[df["warmup_complete"].astype(bool) & df["bin_net_pos_5"].notna()].dropna(subset=FACTOR_COLUMNS)
        tr, ev = _purged_split(sub)
        Xtr, ytr = tr[FACTOR_COLUMNS].values, tr["bin_net_pos_5"].astype(int).values
        Xev, yev = ev[FACTOR_COLUMNS].values, ev["bin_net_pos_5"].astype(int).values
        for name, clf in _build_classifiers().items():
            t0 = time.perf_counter()
            clf.fit(Xtr, ytr)
            fit_ms = (time.perf_counter() - t0) * 1000.0
            p1 = clf.predict_proba(Xev)[:, 1]
            yhat = (p1 >= 0.50).astype(int)
            sim = _simulate_non_overlapping_trades(ev, p1, "fwd_net_5", 0.50, 5)
            task_c_rows.append({
                "stock": sym, "model": name, "n_train": len(tr), "n_eval": len(ev),
                "roc_auc": round(float(roc_auc_score(yev, p1)), 4) if len(np.unique(yev)) > 1 else 0.5,
                "pr_auc": round(float(average_precision_score(yev, p1)), 4) if len(np.unique(yev)) > 1 else 0.0,
                "log_loss": round(float(log_loss(yev, np.column_stack([1 - p1, p1]), labels=[0, 1])), 4),
                "brier": round(float(brier_score_loss(yev, p1)), 4),
                "precision": round(float(precision_score(yev, yhat, zero_division=0)), 4),
                "recall": round(float(recall_score(yev, yhat, zero_division=0)), 4),
                "fit_ms": round(fit_ms, 1),
                **sim,
            })

    # --- Feature Ablations (XGBoost for Task A & Task C, Ridge for Task B) ---
    ablation_rows: list[dict[str, Any]] = []
    for fset_name, fcols in feature_sets.items():
        for sym, df in frames.items():
            sub_a = df[df["warmup_complete"].astype(bool) & df["target"].notna()].dropna(subset=fcols)
            tr_a, ev_a = _purged_split(sub_a)
            clf_a = _build_classifiers()["XGBoost"]
            clf_a.fit(tr_a[fcols].values, tr_a["target"].astype(int).values)
            pa = clf_a.predict_proba(ev_a[fcols].values)
            bal_a = balanced_accuracy_score(ev_a["target"].astype(int).values, np.argmax(pa, axis=1))
            ll_a = log_loss(ev_a["target"].astype(int).values, pa, labels=[0, 1, 2])

            sub_b = df[df["warmup_complete"].astype(bool) & df["fwd_rv_5"].notna()].dropna(subset=fcols)
            tr_b, ev_b = _purged_split(sub_b)
            reg_b = _build_regressors()["Ridge"]
            reg_b.fit(tr_b[fcols].values, tr_b["fwd_rv_5"].values)
            pb = np.clip(reg_b.predict(ev_b[fcols].values), 0.0, None)
            sp_b = spearmanr(pb, ev_b["fwd_rv_5"].values)[0] if np.std(pb) > 0 else 0.0
            mae_b = mean_absolute_error(ev_b["fwd_rv_5"].values, pb)

            ablation_rows.append({
                "feature_set": fset_name, "n_features": len(fcols), "stock": sym,
                "dir_bal_acc": round(float(bal_a), 4), "dir_log_loss": round(float(ll_a), 4),
                "vol_spearman": round(float(sp_b), 4), "vol_mae": round(float(mae_b), 4),
            })

    # Aggregate means across 5 stocks
    df_a = pd.DataFrame(task_a_rows)
    df_b = pd.DataFrame(task_b_rows)
    df_c = pd.DataFrame(task_c_rows)
    df_ab = pd.DataFrame(ablation_rows)

    agg_a = df_a.groupby("model")[["bal_acc", "macro_f1", "log_loss", "brier", "fit_ms"]].mean().round(4).sort_values("log_loss")
    agg_b = df_b.groupby("model")[["mae", "rmse", "r2", "spearman", "fit_ms"]].mean().round(4).sort_values("mae")
    agg_c = df_c.groupby("model")[["roc_auc", "pr_auc", "log_loss", "brier", "total_net_pct", "avg_net_pct", "trades", "win_rate_pct", "max_dd_pct"]].mean().round(4).sort_values("roc_auc", ascending=False)
    agg_ab = df_ab.groupby("feature_set")[["n_features", "dir_bal_acc", "dir_log_loss", "vol_spearman", "vol_mae"]].mean().round(4)

    # Save 4 clean dark-mode plots
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    _style_ax(ax)
    ax.bar(agg_a.index, agg_a["bal_acc"], color="#3B82F6")
    ax.axhline(1 / 3, color="#F59E0B", linestyle="--", label="Random (0.333)")
    ax.set_title("Task A — Mean Balanced Accuracy Across 5 NSE Stocks (Directional 5d)", fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", rotation=18)
    ax.legend(facecolor="#0F172B", edgecolor="#334155")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "01_directional_models_comparison.png", dpi=140, facecolor="#070D1B"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.2, 4.0))
    _style_ax(ax)
    clrs = ["#F59E0B" if "Baseline" in m else "#10B981" for m in agg_b.index]
    ax.bar(agg_b.index, agg_b["mae"], color=clrs)
    ax.set_title("Task B — Mean 5d Realized Volatility MAE (Lower is Better, 5 Stocks)", fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout(); fig.savefig(PLOT_DIR / "02_volatility_models_vs_baseline.png", dpi=140, facecolor="#070D1B"); plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))
    _style_ax(ax1); _style_ax(ax2)
    ax1.bar(agg_c.index, agg_c["roc_auc"], color="#8B5CF6")
    ax1.axhline(0.5, color="#F59E0B", linestyle="--", label="Random (0.50)")
    ax1.set_title("Task C — Mean ROC-AUC (5d Net > 0)", fontsize=10, fontweight="bold")
    ax1.tick_params(axis="x", rotation=20)
    ax1.legend(facecolor="#0F172B", edgecolor="#334155")
    t_clrs = ["#10B981" if v >= 0 else "#EF4444" for v in agg_c["total_net_pct"]]
    ax2.bar(agg_c.index, agg_c["total_net_pct"], color=t_clrs)
    ax2.axhline(0, color="#94A3B8", linestyle="--")
    ax2.set_title("Task C — Mean Total Net Return % (after 0.37% RT cost)", fontsize=10, fontweight="bold")
    ax2.tick_params(axis="x", rotation=20)
    fig.tight_layout(); fig.savefig(PLOT_DIR / "03_trade_quality_auc_and_net_return.png", dpi=140, facecolor="#070D1B"); plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0))
    _style_ax(ax1); _style_ax(ax2)
    ax1.bar(agg_ab.index, agg_ab["dir_log_loss"], color="#3B82F6")
    ax1.set_title("Ablation — Task A Mean Log Loss (Lower Better)", fontsize=10, fontweight="bold")
    ax1.tick_params(axis="x", rotation=25)
    ax2.bar(agg_ab.index, agg_ab["vol_spearman"], color="#10B981")
    ax2.set_title("Ablation — Task B Mean Vol Spearman ρ (Higher Better)", fontsize=10, fontweight="bold")
    ax2.tick_params(axis="x", rotation=25)
    fig.tight_layout(); fig.savefig(PLOT_DIR / "04_feature_ablation_comparison.png", dpi=140, facecolor="#070D1B"); plt.close(fig)

    results = {
        "round_trip_cost_pct": round(rt_cost * 100.0, 3),
        "task_a_per_stock": task_a_rows,
        "task_a_mean": agg_a.reset_index().to_dict(orient="records"),
        "task_b_per_stock": task_b_rows,
        "task_b_mean": agg_b.reset_index().to_dict(orient="records"),
        "task_c_per_stock": task_c_rows,
        "task_c_mean": agg_c.reset_index().to_dict(orient="records"),
        "ablation_mean": agg_ab.reset_index().to_dict(orient="records"),
    }
    (OUT_DIR / "phase32_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("=== TASK A (Mean 5 Stocks, sorted by Log Loss) ===")
    print(agg_a.to_string())
    print("\n=== TASK B (Mean 5 Stocks, sorted by MAE) ===")
    print(agg_b.to_string())
    print("\n=== TASK C (Mean 5 Stocks, sorted by ROC-AUC) ===")
    print(agg_c.to_string())
    print("\n=== FEATURE ABLATIONS (Mean 5 Stocks) ===")
    print(agg_ab.to_string())


if __name__ == "__main__":
    main()
