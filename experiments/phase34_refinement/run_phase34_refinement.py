"""Phase 34 — Final Feature Selection and Model Refinement (strictly experimental).

CatBoost is explicitly excluded. Zero changes to production models, configs, or UI.
All splits use strict chronological ordering with explicit label-maturity purging.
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
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from experiments.phase31_eda.run_eda_signal_audit import STOCKS, compute_candidate_features
from src.backtesting.costs import estimate_round_trip_cost_pct
from src.features.feature_pipeline import FACTOR_COLUMNS

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "phase34_refinement"
PLOT_DIR = OUT_DIR / "plots"
SEED = 42

F_SETS = {
    "A_orig5": list(FACTOR_COLUMNS),
    "B_minus_vp": [c for c in FACTOR_COLUMNS if c != "factor_volume_pressure"],
    "C_vol_focused": ["factor_volatility", "factor_market_regime", "cand_range_pct", "cand_vix_chg_5"],
    "D_dir_nifty_rs20": list(FACTOR_COLUMNS) + ["cand_nifty_rs_20"],
    "E_combined_8": list(FACTOR_COLUMNS) + ["cand_nifty_rs_20", "cand_range_pct", "cand_vix_chg_5"],
}


def _prepare_frame(path: Path, rt_cost: float) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="Date", parse_dates=True).sort_index()
    cands = compute_candidate_features(df)
    out = pd.concat([df, cands], axis=1)
    op = out["Adj Open"] if "Adj Open" in out.columns else out["Open"]
    cl = out["Adj Close"] if "Adj Close" in out.columns else out["Close"]
    ret = cl.pct_change()
    idx_ser = pd.Series(out.index, index=out.index)
    out["hist_rv_20"] = ret.rolling(20, min_periods=10).std() * np.sqrt(252)

    for h in [1, 3, 5, 10, 20]:
        gross = (op.shift(-(1 + h)) / op.shift(-1)) - 1.0
        net = gross - rt_cost
        out[f"fwd_gross_{h}"] = gross
        out[f"fwd_net_{h}"] = net
        out[f"mat_date_{h}"] = idx_ser.shift(-(1 + h))
        # 3-class directional target (symmetric +/- 0.005 net band matching settings.yaml)
        lbl = np.where(net > 0.005, 2, np.where(net < -0.005, 0, 1)).astype(float)
        out[f"dir_cls_{h}"] = np.where(net.notna(), lbl, np.nan)
        out[f"bin_net_pos_{h}"] = np.where(net.notna(), (net > 0).astype(float), np.nan)
        out[f"bin_margin_{h}"] = np.where(net.notna(), (gross > (rt_cost + 0.005)).astype(float), np.nan)
        if h >= 5:
            out[f"fwd_rv_{h}"] = ret.shift(-1).rolling(h).std().shift(-(h - 1)) * np.sqrt(252)
    return out


def _purged_3way_split(df: pd.DataFrame, mat_col: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological 55% train / 15% cal / 30% eval split with explicit maturity purging."""
    s = df.sort_index()
    n = len(s)
    c1 = int(n * 0.55)
    c2 = int(n * 0.70)
    ev = s.iloc[c2:].copy()
    cal_pool = s.iloc[c1:c2].copy()
    tr_pool = s.iloc[:c1].copy()
    if ev.empty or cal_pool.empty or tr_pool.empty:
        return tr_pool.iloc[:0], cal_pool.iloc[:0], ev
    cal = cal_pool[pd.to_datetime(cal_pool[mat_col]) < ev.index[0]].copy()
    cal_start = cal.index[0] if not cal.empty else ev.index[0]
    tr = tr_pool[pd.to_datetime(tr_pool[mat_col]) < cal_start].copy()
    return tr, cal, ev


def _multiclass_brier(y_true: np.ndarray, probs: np.ndarray, n_classes: int = 3) -> float:
    oh = np.eye(n_classes)[y_true.astype(int)]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def _ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_val = 0.0
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1]) if b > 0 else (conf >= edges[b]) & (conf <= edges[b + 1])
        if np.any(m):
            ece_val += (m.sum() / len(y_true)) * abs(acc[m].mean() - conf[m].mean())
    return float(ece_val)


def _temp_scale_fit_apply(p_cal: np.ndarray, y_cal: np.ndarray, p_eval: np.ndarray) -> tuple[np.ndarray, float]:
    def _apply(probs: np.ndarray, temp: float) -> np.ndarray:
        log_p = np.log(np.clip(probs, 1e-8, 1.0)) / temp
        log_p -= log_p.max(axis=1, keepdims=True)
        e = np.exp(log_p)
        return e / e.sum(axis=1, keepdims=True)

    res = minimize_scalar(
        lambda t: log_loss(y_cal, _apply(p_cal, t), labels=[0, 1, 2]),
        bounds=(0.25, 10.0),
        method="bounded",
    )
    t_opt = float(res.x)
    return _apply(p_eval, t_opt), t_opt


def _isotonic_fit_apply(p_cal: np.ndarray, y_cal: np.ndarray, p_eval: np.ndarray) -> np.ndarray:
    out = np.zeros_like(p_eval)
    for k in range(p_eval.shape[1]):
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p_cal[:, k], (y_cal == k).astype(float))
        out[:, k] = iso.predict(p_eval[:, k])
    s = out.sum(axis=1, keepdims=True)
    return np.where(s > 0, out / s, np.full_like(out, 1.0 / out.shape[1]))


def _platt_fit_apply(p_cal: np.ndarray, y_cal: np.ndarray, p_eval: np.ndarray) -> np.ndarray:
    out = np.zeros_like(p_eval)
    for k in range(p_eval.shape[1]):
        lr = LogisticRegression(C=1.0, max_iter=500)
        z_cal = np.log(np.clip(p_cal[:, k], 1e-6, 1 - 1e-6) / np.clip(1 - p_cal[:, k], 1e-6, 1 - 1e-6)).reshape(-1, 1)
        z_ev = np.log(np.clip(p_eval[:, k], 1e-6, 1 - 1e-6) / np.clip(1 - p_eval[:, k], 1e-6, 1 - 1e-6)).reshape(-1, 1)
        if len(np.unique((y_cal == k).astype(int))) < 2:
            out[:, k] = p_eval[:, k]
        else:
            lr.fit(z_cal, (y_cal == k).astype(int))
            out[:, k] = lr.predict_proba(z_ev)[:, 1]
    s = out.sum(axis=1, keepdims=True)
    return np.where(s > 0, out / s, np.full_like(out, 1.0 / out.shape[1]))


def _sim_non_overlap(eval_df: pd.DataFrame, p1: np.ndarray, net_col: str, thr: float, h: int) -> dict[str, Any]:
    eq, peak, max_dd = 1.0, 1.0, 0.0
    rets: list[float] = []
    i = 0
    while i < len(eval_df):
        if p1[i] >= thr:
            r = float(eval_df[net_col].iloc[i])
            if np.isfinite(r):
                rets.append(r)
                eq *= 1.0 + r
                peak = max(peak, eq)
                max_dd = max(max_dd, (peak - eq) / peak)
                i += h
                continue
        i += 1
    if not rets:
        return {"trades": 0, "net_pct": 0.0, "max_dd_pct": 0.0, "win_rate_pct": 0.0}
    arr = np.asarray(rets)
    return {
        "trades": int(len(arr)),
        "net_pct": round(float((eq - 1.0) * 100.0), 2),
        "max_dd_pct": round(float(max_dd * 100.0), 2),
        "win_rate_pct": round(float((arr > 0).mean() * 100.0), 2),
    }


def _build_dir_models() -> dict[str, Any]:
    return {
        "XGB_base": xgb.XGBClassifier(
            n_estimators=80, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.5, random_state=SEED,
            eval_metric="mlogloss", verbosity=0,
        ),
        "XGB_reg_strong": xgb.XGBClassifier(
            n_estimators=60, max_depth=2, learning_rate=0.04, subsample=0.75,
            colsample_bytree=0.75, reg_alpha=1.5, reg_lambda=4.0, random_state=SEED,
            eval_metric="mlogloss", verbosity=0,
        ),
        "LogReg_balanced": Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=SEED)),
        ]),
        "ExtraTrees_bal": ExtraTreesClassifier(
            n_estimators=150, max_depth=5, min_samples_leaf=10, class_weight="balanced", random_state=SEED, n_jobs=1,
        ),
        "RandomForest_bal": RandomForestClassifier(
            n_estimators=150, max_depth=5, min_samples_leaf=10, class_weight="balanced", random_state=SEED, n_jobs=1,
        ),
        "HistGB_shallow": HistGradientBoostingClassifier(
            max_iter=60, max_depth=2, learning_rate=0.04, min_samples_leaf=25, l2_regularization=2.0, random_state=SEED,
        ),
        "MLP_reg": Pipeline([
            ("sc", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(24, 12), alpha=1.0, max_iter=400, early_stopping=True, random_state=SEED)),
        ]),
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

    # --- 1. Directional Refinement (4 horizons x 7 models, A_orig5) ---
    dir_rows: list[dict[str, Any]] = []
    for h in [1, 3, 5, 10]:
        tcol, mcol = f"dir_cls_{h}", f"mat_date_{h}"
        for sym, df in frames.items():
            sub = df[df["warmup_complete"].astype(bool) & df[tcol].notna()].dropna(subset=F_SETS["A_orig5"])
            tr, cal, ev = _purged_3way_split(sub, mcol)
            tr_full = pd.concat([tr, cal])
            Xtr, ytr = tr_full[F_SETS["A_orig5"]].values, tr_full[tcol].astype(int).values
            Xev, yev = ev[F_SETS["A_orig5"]].values, ev[tcol].astype(int).values
            for mname, clf in _build_dir_models().items():
                clf.fit(Xtr, ytr)
                p = clf.predict_proba(Xev)
                yhat = np.argmax(p, axis=1)
                dir_rows.append({
                    "horizon": h, "stock": sym, "model": mname,
                    "bal_acc": round(float(balanced_accuracy_score(yev, yhat)), 4),
                    "macro_f1": round(float(f1_score(yev, yhat, average="macro", zero_division=0)), 4),
                    "log_loss": round(float(log_loss(yev, p, labels=[0, 1, 2])), 4),
                    "brier": round(_multiclass_brier(yev, p, 3), 4),
                    "ece": round(_ece(yev, p), 4),
                })
    agg_dir = pd.DataFrame(dir_rows).groupby(["horizon", "model"])[["bal_acc", "macro_f1", "log_loss", "brier", "ece"]].mean().round(4).reset_index()

    # --- 2. Feature Selection (XGB_base on 5d dir, Ridge on 5d & 10d vol) ---
    fs_rows: list[dict[str, Any]] = []
    for fname, fcols in F_SETS.items():
        for sym, df in frames.items():
            sub_d = df[df["warmup_complete"].astype(bool) & df["dir_cls_5"].notna()].dropna(subset=fcols)
            tr_d, cal_d, ev_d = _purged_3way_split(sub_d, "mat_date_5")
            tr_df = pd.concat([tr_d, cal_d])
            clf = _build_dir_models()["XGB_base"]
            clf.fit(tr_df[fcols].values, tr_df["dir_cls_5"].astype(int).values)
            pd_ = clf.predict_proba(ev_d[fcols].values)
            bal = balanced_accuracy_score(ev_d["dir_cls_5"].astype(int).values, np.argmax(pd_, axis=1))
            ll = log_loss(ev_d["dir_cls_5"].astype(int).values, pd_, labels=[0, 1, 2])

            sub_v = df[df["warmup_complete"].astype(bool) & df["fwd_rv_5"].notna()].dropna(subset=fcols)
            tr_v, cal_v, ev_v = _purged_3way_split(sub_v, "mat_date_5")
            tr_vf = pd.concat([tr_v, cal_v])
            reg = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=10.0))])
            reg.fit(tr_vf[fcols].values, tr_vf["fwd_rv_5"].values)
            pv = np.clip(reg.predict(ev_v[fcols].values), 0.0, None)
            sp = spearmanr(pv, ev_v["fwd_rv_5"].values)[0] if np.std(pv) > 0 else 0.0
            mae = mean_absolute_error(ev_v["fwd_rv_5"].values, pv)

            fs_rows.append({"feature_set": fname, "stock": sym, "dir5_bal_acc": bal, "dir5_log_loss": ll, "vol5_mae": mae, "vol5_spearman": sp})
    agg_fs = pd.DataFrame(fs_rows).groupby("feature_set")[["dir5_bal_acc", "dir5_log_loss", "vol5_mae", "vol5_spearman"]].mean().round(4).reset_index()

    # --- 3. Volatility Refinement (5, 10, 20d on C_vol_focused) ---
    vol_rows: list[dict[str, Any]] = []
    vfcols = F_SETS["C_vol_focused"]
    for h in [5, 10, 20]:
        tcol, mcol = f"fwd_rv_{h}", f"mat_date_{h}"
        for sym, df in frames.items():
            sub = df[df["warmup_complete"].astype(bool) & df[tcol].notna()].dropna(subset=vfcols + ["hist_rv_20"])
            tr, cal, ev = _purged_3way_split(sub, mcol)
            trf = pd.concat([tr, cal])
            Xtr, ytr = trf[vfcols].values, trf[tcol].values
            Xev, yev = ev[vfcols].values, ev[tcol].values
            preds_map = {
                "Baseline_HistRV20": ev["hist_rv_20"].values,
                "Baseline_TrainMean": np.full_like(yev, ytr.mean()),
                "Ridge": Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=10.0))]).fit(Xtr, ytr).predict(Xev),
                "RandomForestReg": RandomForestRegressor(n_estimators=120, max_depth=5, min_samples_leaf=8, random_state=SEED, n_jobs=1).fit(Xtr, ytr).predict(Xev),
                "XGBRegressor": xgb.XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.5, random_state=SEED, verbosity=0).fit(Xtr, ytr).predict(Xev),
                "HistGBReg": HistGradientBoostingRegressor(max_iter=60, max_depth=2, learning_rate=0.04, min_samples_leaf=25, l2_regularization=2.0, random_state=SEED).fit(Xtr, ytr).predict(Xev),
            }
            for mname, pr in preds_map.items():
                pr = np.clip(pr, 0.0, None)
                sp = spearmanr(pr, yev)[0] if np.std(pr) > 0 else 0.0
                vol_rows.append({
                    "horizon": h, "stock": sym, "model": mname,
                    "mae": round(float(mean_absolute_error(yev, pr)), 4),
                    "rmse": round(float(np.sqrt(mean_squared_error(yev, pr))), 4),
                    "r2": round(float(r2_score(yev, pr)), 4),
                    "spearman": round(float(sp), 4),
                })
    agg_vol = pd.DataFrame(vol_rows).groupby(["horizon", "model"])[["mae", "rmse", "r2", "spearman"]].mean().round(4).reset_index()

    # --- 4. Cost-Aware Trade Quality (5d & 10d, net>0 vs margin>0.5%) ---
    ca_rows: list[dict[str, Any]] = []
    for h in [5, 10]:
        for target_type in ["bin_net_pos", "bin_margin"]:
            tcol, mcol, net_col = f"{target_type}_{h}", f"mat_date_{h}", f"fwd_net_{h}"
            for sym, df in frames.items():
                sub = df[df["warmup_complete"].astype(bool) & df[tcol].notna()].dropna(subset=F_SETS["A_orig5"])
                tr, cal, ev = _purged_3way_split(sub, mcol)
                trf = pd.concat([tr, cal])
                clf = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.25, max_iter=1000, random_state=SEED))])
                clf.fit(trf[F_SETS["A_orig5"]].values, trf[tcol].astype(int).values)
                p1 = clf.predict_proba(ev[F_SETS["A_orig5"]].values)[:, 1]
                yev = ev[tcol].astype(int).values
                auc = roc_auc_score(yev, p1) if len(np.unique(yev)) > 1 else 0.5
                sim = _sim_non_overlap(ev, p1, net_col, 0.50, h)
                ca_rows.append({"horizon": h, "target": target_type, "stock": sym, "roc_auc": auc, "brier": brier_score_loss(yev, p1), **sim})
    agg_ca = pd.DataFrame(ca_rows).groupby(["horizon", "target"])[["roc_auc", "brier", "trades", "net_pct", "max_dd_pct", "win_rate_pct"]].mean().round(4).reset_index()

    # --- 5. Calibration Comparison (XGB_base, 5d directional, strict 3-way purged split) ---
    cal_rows: list[dict[str, Any]] = []
    temps: list[float] = []
    for sym, df in frames.items():
        sub = df[df["warmup_complete"].astype(bool) & df["dir_cls_5"].notna()].dropna(subset=F_SETS["A_orig5"])
        tr, cal, ev = _purged_3way_split(sub, "mat_date_5")
        if len(tr) < 100 or len(cal) < 30 or len(ev) < 30:
            continue
        clf = _build_dir_models()["XGB_base"]
        clf.fit(tr[F_SETS["A_orig5"]].values, tr["dir_cls_5"].astype(int).values)
        p_cal = clf.predict_proba(cal[F_SETS["A_orig5"]].values)
        p_ev = clf.predict_proba(ev[F_SETS["A_orig5"]].values)
        y_cal = cal["dir_cls_5"].astype(int).values
        y_ev = ev["dir_cls_5"].astype(int).values

        p_iso = _isotonic_fit_apply(p_cal, y_cal, p_ev)
        p_platt = _platt_fit_apply(p_cal, y_cal, p_ev)
        p_temp, t_opt = _temp_scale_fit_apply(p_cal, y_cal, p_ev)
        temps.append(t_opt)
        for cname, pr in [("raw", p_ev), ("isotonic", p_iso), ("platt", p_platt), ("temperature", p_temp)]:
            cal_rows.append({
                "stock": sym, "method": cname,
                "log_loss": float(log_loss(y_ev, pr, labels=[0, 1, 2])),
                "brier": _multiclass_brier(y_ev, pr, 3),
                "ece": _ece(y_ev, pr),
            })
    agg_cal = pd.DataFrame(cal_rows).groupby("method")[["log_loss", "brier", "ece"]].mean().round(4).reset_index()

    # Plots
    fig, ax = plt.subplots(figsize=(9.2, 4.0))
    _style_ax(ax)
    d5 = agg_dir[agg_dir["horizon"] == 5].sort_values("log_loss")
    ax.bar(d5["model"], d5["log_loss"], color="#3B82F6")
    ax.set_title("Phase 34 — 5d Directional Log Loss (Lower Better, 5-Stock Mean)", fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", rotation=22)
    fig.tight_layout(); fig.savefig(PLOT_DIR / "01_dir5_log_loss.png", dpi=140, facecolor="#070D1B"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    _style_ax(ax)
    ax.bar(agg_cal["method"], agg_cal["ece"], color=["#94A3B8", "#F59E0B", "#8B5CF6", "#10B981"])
    ax.set_title("Phase 34 — Calibration ECE Comparison (XGB_base, 5-Stock Mean)", fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "02_calibration_ece.png", dpi=140, facecolor="#070D1B"); plt.close(fig)

    results = {
        "directional_mean": agg_dir.to_dict(orient="records"),
        "feature_selection_mean": agg_fs.to_dict(orient="records"),
        "volatility_mean": agg_vol.to_dict(orient="records"),
        "cost_aware_mean": agg_ca.to_dict(orient="records"),
        "calibration_mean": agg_cal.to_dict(orient="records"),
        "mean_temp_opt": round(float(np.mean(temps)), 3) if temps else None,
        "catboost_excluded": True,
    }
    (OUT_DIR / "phase34_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== FEATURE SELECTION (5-Stock Mean) ===")
    print(agg_fs.to_string(index=False))
    print("\n=== DIRECTIONAL REFINEMENT (5d, 5-Stock Mean) ===")
    print(d5.to_string(index=False))
    print("\n=== VOLATILITY REFINEMENT (C_vol_focused, 5-Stock Mean) ===")
    print(agg_vol.to_string(index=False))
    print("\n=== COST-AWARE TRADE QUALITY (LogReg, 5-Stock Mean) ===")
    print(agg_ca.to_string(index=False))
    print("\n=== CALIBRATION COMPARISON (XGB_base 5d, 5-Stock Mean) ===")
    print(agg_cal.to_string(index=False))
    print("Mean opt temperature:", results["mean_temp_opt"])


if __name__ == "__main__":
    main()
