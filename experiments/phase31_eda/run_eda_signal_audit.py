"""Comprehensive EDA & Predictive Signal Audit (strictly analytical, zero production edits).

Analyzes the existing 5-factor feature pipeline across all 5 NSE stocks:
- RELIANCE.NS (data/processed/features.csv)
- HDFCBANK.NS, INFY.NS, TCS.NS, ICICIBANK.NS (data/reports/multi_stock_research/*_features.csv)

Computes:
1. Summary statistics, skewness, missingness, outlier rates, factor correlations.
2. Forward-return IC (Spearman & Pearson + BH-FDR q-values) across 1, 3, 5, 10 sessions
   for direction (ret_h), magnitude (|ret_h|), and realized volatility (rv_h).
3. Quantile spread (Q5 - Q1) for each factor on 5-session net forward returns.
4. Yearly stability, market-regime segmentation, and cross-stock consistency.
5. Candidate feature discovery (causal formulas, IC vs direction & magnitude, redundancy).
6. Target variable investigation (BUY/SELL/HOLD balance, P(gross > RT_cost), P(net > 0)).
7. Saves 6 diagnostic plots + eda_results.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.backtesting.costs import estimate_round_trip_cost_pct
from src.features.feature_pipeline import FACTOR_COLUMNS
from src.labels.target_generator import generate_forward_labels

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "phase31_eda"
PLOT_DIR = OUT_DIR / "plots"

STOCKS = {
    "RELIANCE.NS": ROOT / "data" / "processed" / "features.csv",
    "HDFCBANK.NS": ROOT / "data" / "reports" / "multi_stock_research" / "hdfcbank_features.csv",
    "INFY.NS": ROOT / "data" / "reports" / "multi_stock_research" / "infy_features.csv",
    "TCS.NS": ROOT / "data" / "reports" / "multi_stock_research" / "tcs_features.csv",
    "ICICIBANK.NS": ROOT / "data" / "reports" / "multi_stock_research" / "icicibank_features.csv",
}
HORIZONS = [1, 3, 5, 10]
SHORT_NAMES = {
    "factor_trend": "Trend",
    "factor_momentum": "Momentum",
    "factor_volatility": "Volatility",
    "factor_volume_pressure": "VolPressure",
    "factor_market_regime": "MktRegime",
}


def bh_fdr(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjustment without statsmodels."""
    n = len(pvals)
    if n == 0:
        return []
    arr = np.asarray(pvals, dtype=float)
    order = np.argsort(arr)
    ranked = arr[order]
    adj = np.empty(n, dtype=float)
    running_min = 1.0
    for i in range(n - 1, -1, -1):
        val = ranked[i] * n / (i + 1)
        running_min = min(running_min, val)
        adj[i] = running_min
    out = np.empty(n, dtype=float)
    out[order] = np.clip(adj, 0.0, 1.0)
    return [float(x) for x in out]


def compute_candidate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal candidate features at day-T close for discovery only."""
    out = pd.DataFrame(index=df.index)
    close = df["Adj Close"] if "Adj Close" in df.columns else df["Close"]
    open_px = df["Adj Open"] if "Adj Open" in df.columns else df["Open"]
    high = df["Adj High"] if "Adj High" in df.columns else df["High"]
    low = df["Adj Low"] if "Adj Low" in df.columns else df["Low"]
    vol = df["Volume"].astype(float)

    # 1. Raw RSI(14) deviation & 5d RSI slope
    if "RSI_14" in df.columns:
        out["cand_rsi_14"] = df["RSI_14"]
        out["cand_rsi_slope_5"] = df["RSI_14"].diff(5)

    # 2. ADX(14) (Wilder-smoothed trend strength)
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    up_move = high.diff()
    dn_move = -low.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    atr14 = tr.ewm(alpha=1 / 14, adjust=False).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr14.replace(0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr14.replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    out["cand_adx_14"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    # 3. ATR percentile (252d rolling)
    atr_pct = atr14 / close.replace(0, np.nan)
    out["cand_atr_pct_252"] = atr_pct.rolling(252, min_periods=20).rank(pct=True)

    # 4. Relative Volume (20d)
    out["cand_rel_vol_20"] = vol / vol.rolling(20, min_periods=10).mean().replace(0, np.nan)

    # 5. Rolling VWAP(20) proxy deviation
    tp = (high + low + close) / 3.0
    vwap20 = (tp * vol).rolling(20, min_periods=10).sum() / vol.rolling(20, min_periods=10).sum().replace(0, np.nan)
    out["cand_vwap_dev_20"] = (close / vwap20) - 1.0

    # 6. Bollinger %B (20, 2)
    ma20 = close.rolling(20, min_periods=10).mean()
    sd20 = close.rolling(20, min_periods=10).std()
    bb_up = ma20 + 2.0 * sd20
    bb_lo = ma20 - 2.0 * sd20
    out["cand_bb_pctb_20"] = (close - bb_lo) / (bb_up - bb_lo).replace(0, np.nan)

    # 7. EMA20 & EMA50 distance
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    out["cand_ema20_dist"] = (close / ema20) - 1.0
    out["cand_ema50_dist"] = (close / ema50) - 1.0

    # 8. Overnight gap & intraday range%
    out["cand_overnight_gap"] = (open_px / close.shift(1)) - 1.0
    out["cand_range_pct"] = (high - low) / close.replace(0, np.nan)

    # 9. NIFTY 50 relative strength (5d & 20d)
    if "NIFTY_Close" in df.columns:
        out["cand_nifty_rs_5"] = close.pct_change(5) - df["NIFTY_Close"].pct_change(5)
        out["cand_nifty_rs_20"] = close.pct_change(20) - df["NIFTY_Close"].pct_change(20)

    # 10. India VIX 5d change
    if "India_VIX" in df.columns:
        out["cand_vix_chg_5"] = df["India_VIX"].pct_change(5)

    return out


def _corr_pair(x: pd.Series, y: pd.Series) -> dict[str, Any]:
    valid = pd.concat([x, y], axis=1).dropna()
    if len(valid) < 25:
        return {"n": int(len(valid)), "spearman": 0.0, "spearman_p": 1.0, "pearson": 0.0, "pearson_p": 1.0}
    sr, sp = spearmanr(valid.iloc[:, 0], valid.iloc[:, 1])
    pr, pp = pearsonr(valid.iloc[:, 0], valid.iloc[:, 1])
    return {
        "n": int(len(valid)),
        "spearman": round(float(sr), 4),
        "spearman_p": float(sp),
        "pearson": round(float(pr), 4),
        "pearson_p": float(pp),
    }


def _add_forward_targets(df: pd.DataFrame, rt_cost: float) -> pd.DataFrame:
    out = df.copy()
    op = out["Adj Open"] if "Adj Open" in out.columns else out["Open"]
    cl = out["Adj Close"] if "Adj Close" in out.columns else out["Close"]
    daily_ret = cl.pct_change()
    for h in HORIZONS:
        gross = (op.shift(-(1 + h)) / op.shift(-1)) - 1.0
        out[f"fwd_gross_{h}"] = gross
        out[f"fwd_net_{h}"] = gross - rt_cost
        out[f"fwd_abs_{h}"] = gross.abs()
        out[f"fwd_rv_{h}"] = daily_ret.shift(-1).rolling(h).std().shift(-(h - 1)) * np.sqrt(252)
    return out


def _style_dark_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#0F172B")
    ax.tick_params(colors="#CBD5E1", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(color="#1E293B", linewidth=0.6, alpha=0.8)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["figure.facecolor"] = "#070D1B"
    plt.rcParams["text.color"] = "#E6EDF7"
    plt.rcParams["axes.labelcolor"] = "#CBD5E1"
    plt.rcParams["axes.titlecolor"] = "#F8FAFC"

    rt_cost = float(estimate_round_trip_cost_pct())
    inventory: dict[str, Any] = {}
    stock_frames: dict[str, pd.DataFrame] = {}

    for sym, path in STOCKS.items():
        if not path.exists():
            continue
        df = pd.read_csv(path, index_col="Date", parse_dates=True).sort_index()
        df = _add_forward_targets(df, rt_cost)
        stock_frames[sym] = df
        ready = df[df["warmup_complete"].astype(bool)] if "warmup_complete" in df.columns else df.dropna(subset=FACTOR_COLUMNS)
        inventory[sym] = {
            "rows_total": int(len(df)),
            "rows_post_warmup": int(len(ready)),
            "start": df.index[0].strftime("%Y-%m-%d"),
            "end": df.index[-1].strftime("%Y-%m-%d"),
            "warmup_start": ready.index[0].strftime("%Y-%m-%d") if not ready.empty else None,
            "missing_factor_pct": round(float(ready[FACTOR_COLUMNS].isna().mean().mean() * 100), 3) if not ready.empty else None,
            "vix_fallback_pct": round(float(df["vix_is_fallback"].mean() * 100), 2) if "vix_is_fallback" in df.columns else None,
        }

    # Anchor deep EDA on RELIANCE.NS (primary production dataset) + cross-stock pooled panel
    rel = stock_frames["RELIANCE.NS"]
    rel_ready = rel[rel["warmup_complete"].astype(bool)].copy()

    # --- 1. Summary stats on RELIANCE.NS ---
    factor_stats: dict[str, dict[str, Any]] = {}
    for col in FACTOR_COLUMNS:
        s = rel_ready[col].dropna()
        z = (s - s.mean()) / s.std() if s.std() > 0 else pd.Series(0.0, index=s.index)
        factor_stats[col] = {
            "n": int(len(s)),
            "mean": round(float(s.mean()), 4),
            "median": round(float(s.median()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
            "skew": round(float(s.skew()), 4),
            "missing_pct": round(float(rel_ready[col].isna().mean() * 100), 3),
            "outlier_z3_pct": round(float((z.abs() > 3.0).mean() * 100), 3),
        }

    # --- 2. Factor correlation matrix ---
    corr_pearson = rel_ready[FACTOR_COLUMNS].corr(method="pearson").round(4)
    corr_spearman = rel_ready[FACTOR_COLUMNS].corr(method="spearman").round(4)

    # --- 3. Predictive Signal Audit (RELIANCE.NS + BH-FDR) ---
    ic_rows: list[dict[str, Any]] = []
    for col in FACTOR_COLUMNS:
        for h in HORIZONS:
            c_dir = _corr_pair(rel_ready[col], rel_ready[f"fwd_net_{h}"])
            c_mag = _corr_pair(rel_ready[col], rel_ready[f"fwd_abs_{h}"])
            c_vol = _corr_pair(rel_ready[col], rel_ready[f"fwd_rv_{h}"])
            ic_rows.append(
                {
                    "factor": col,
                    "horizon": h,
                    "n": c_dir["n"],
                    "dir_spearman": c_dir["spearman"],
                    "dir_p": c_dir["spearman_p"],
                    "dir_pearson": c_dir["pearson"],
                    "mag_spearman": c_mag["spearman"],
                    "mag_p": c_mag["spearman_p"],
                    "vol_spearman": c_vol["spearman"],
                    "vol_p": c_vol["spearman_p"],
                }
            )
    dir_q = bh_fdr([r["dir_p"] for r in ic_rows])
    mag_q = bh_fdr([r["mag_p"] for r in ic_rows])
    vol_q = bh_fdr([r["vol_p"] for r in ic_rows])
    for r, dq, mq, vq in zip(ic_rows, dir_q, mag_q, vol_q):
        r["dir_fdr_q"] = round(dq, 5)
        r["mag_fdr_q"] = round(mq, 5)
        r["vol_fdr_q"] = round(vq, 5)

    # --- 4. Quantile spread (Q5 - Q1) on 5d net return ---
    quantile_spreads: dict[str, dict[str, Any]] = {}
    for col in FACTOR_COLUMNS:
        tmp = rel_ready[[col, "fwd_net_5"]].dropna().copy()
        tmp["q"] = pd.qcut(tmp[col], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"], duplicates="drop")
        means = (tmp.groupby("q", observed=False)["fwd_net_5"].mean() * 100.0).round(3).to_dict()
        q1_val = float(means.get("Q1", 0.0))
        q5_val = float(means.get("Q5", 0.0))
        quantile_spreads[col] = {"means_pct": {str(k): float(v) for k, v in means.items()}, "q5_minus_q1_pct": round(q5_val - q1_val, 3)}

    # --- 5. Cross-stock IC consistency (5-session net return) ---
    cross_stock_ic: dict[str, dict[str, float]] = {}
    cross_stock_vol_ic: dict[str, dict[str, float]] = {}
    for sym, df in stock_frames.items():
        r = df[df["warmup_complete"].astype(bool)] if "warmup_complete" in df.columns else df
        cross_stock_ic[sym] = {
            col: _corr_pair(r[col], r["fwd_net_5"])["spearman"] for col in FACTOR_COLUMNS
        }
        cross_stock_vol_ic[sym] = {
            col: _corr_pair(r[col], r["fwd_rv_5"])["spearman"] for col in FACTOR_COLUMNS
        }

    # --- 6. Yearly IC stability (RELIANCE.NS, 5d net return) ---
    yearly_ic: dict[str, dict[str, float]] = {}
    for yr, grp in rel_ready.groupby(rel_ready.index.year):
        if len(grp) < 40:
            continue
        yearly_ic[str(yr)] = {col: _corr_pair(grp[col], grp["fwd_net_5"])["spearman"] for col in FACTOR_COLUMNS}

    # --- 7. Regime segmentation (RELIANCE.NS) ---
    regime_stats: dict[str, dict[str, Any]] = {}
    if "market_regime" in rel_ready.columns:
        for reg, grp in rel_ready.groupby("market_regime"):
            tmp = grp["fwd_net_5"].dropna()
            regime_stats[str(reg)] = {
                "sessions": int(len(grp)),
                "pct_sessions": round(float(len(grp) / len(rel_ready) * 100), 2),
                "mean_fwd_net_5_pct": round(float(tmp.mean() * 100), 3) if len(tmp) else 0.0,
                "mean_fwd_gross_5_pct": round(float(grp["fwd_gross_5"].dropna().mean() * 100), 3) if grp["fwd_gross_5"].notna().any() else 0.0,
                "pct_positive_net_5": round(float((tmp > 0).mean() * 100), 2) if len(tmp) else 0.0,
                "mean_rv_5_pct": round(float(grp["fwd_rv_5"].dropna().mean() * 100), 2) if grp["fwd_rv_5"].notna().any() else 0.0,
            }

    # --- 8. Target Variable Investigation (RELIANCE.NS, all horizons) ---
    target_audit: dict[str, Any] = {"round_trip_cost_pct": round(rt_cost * 100, 3), "horizons": {}}
    labeled_5 = generate_forward_labels(rel)
    rel_cls = labeled_5["target_label"].value_counts(dropna=True).to_dict()
    target_audit["prod_5d_class_counts"] = {str(k): int(v) for k, v in rel_cls.items()}
    total_lbl = sum(rel_cls.values())
    target_audit["prod_5d_class_pct"] = {str(k): round(float(v / total_lbl * 100), 2) for k, v in rel_cls.items()} if total_lbl else {}

    for h in HORIZONS:
        g = rel_ready[f"fwd_gross_{h}"].dropna()
        net = rel_ready[f"fwd_net_{h}"].dropna()
        target_audit["horizons"][str(h)] = {
            "n": int(len(net)),
            "mean_gross_pct": round(float(g.mean() * 100), 3),
            "median_gross_pct": round(float(g.median() * 100), 3),
            "mean_net_pct": round(float(net.mean() * 100), 3),
            "pct_gross_gt_zero": round(float((g > 0).mean() * 100), 2),
            "pct_gross_gt_rt_cost": round(float((g > rt_cost).mean() * 100), 2),
            "pct_net_gt_zero": round(float((net > 0).mean() * 100), 2),
            "mean_abs_move_pct": round(float(g.abs().mean() * 100), 3),
            "cost_to_abs_move_ratio": round(float(rt_cost / g.abs().mean()), 3) if g.abs().mean() > 0 else 0.0,
        }

    # --- 9. Candidate Feature Discovery (RELIANCE.NS) ---
    cand_df = compute_candidate_features(rel).loc[rel_ready.index]
    cand_rows: list[dict[str, Any]] = []
    for ccol in cand_df.columns:
        c_dir = _corr_pair(cand_df[ccol], rel_ready["fwd_net_5"])
        c_vol = _corr_pair(cand_df[ccol], rel_ready["fwd_rv_5"])
        max_existing_corr = 0.0
        max_existing_name = ""
        for fcol in FACTOR_COLUMNS:
            cr = abs(_corr_pair(cand_df[ccol], rel_ready[fcol])["spearman"])
            if cr > max_existing_corr:
                max_existing_corr = cr
                max_existing_name = fcol
        cand_rows.append(
            {
                "candidate": ccol,
                "n": c_dir["n"],
                "dir5_spearman": c_dir["spearman"],
                "dir5_p": c_dir["spearman_p"],
                "vol5_spearman": c_vol["spearman"],
                "vol5_p": c_vol["spearman_p"],
                "max_abs_corr_existing": round(max_existing_corr, 3),
                "most_correlated_existing": max_existing_name,
            }
        )
    cdq = bh_fdr([r["dir5_p"] for r in cand_rows])
    cvq = bh_fdr([r["vol5_p"] for r in cand_rows])
    for r, dq, vq in zip(cand_rows, cdq, cvq):
        r["dir5_fdr_q"] = round(dq, 5)
        r["vol5_fdr_q"] = round(vq, 5)

    # --- PLOTS ---
    # Plot 1: Factor distributions
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    for ax, col in zip(axes, FACTOR_COLUMNS):
        _style_dark_ax(ax)
        ax.hist(rel_ready[col].dropna(), bins=24, color="#3B82F6", alpha=0.82, edgecolor="#070D1B")
        ax.set_title(SHORT_NAMES[col], fontsize=10, fontweight="bold")
        ax.axvline(0.0, color="#F59E0B", linestyle="--", linewidth=1.0)
    fig.suptitle("Phase 31 EDA — RELIANCE.NS Five-Factor Distributions (Post Warm-Up)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "01_factor_distributions.png", dpi=140, facecolor="#070D1B")
    plt.close(fig)

    # Plot 2: Correlation heatmap
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(corr_spearman.values, cmap="coolwarm", vmin=-1, vmax=1)
    labels = [SHORT_NAMES[c] for c in FACTOR_COLUMNS]
    ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right", color="#E6EDF7")
    ax.set_yticks(range(len(labels)), labels, color="#E6EDF7")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr_spearman.values[i, j]:+.2f}", ha="center", va="center", color="#F8FAFC", fontsize=9, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.82)
    ax.set_title("Spearman Correlation Heatmap — Five Factors (RELIANCE.NS)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "02_factor_correlation_heatmap.png", dpi=140, facecolor="#070D1B")
    plt.close(fig)

    # Plot 3: Factor IC vs forward horizon (Direction vs Volatility)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    for ax in (ax1, ax2):
        _style_dark_ax(ax)
    colors = ["#3B82F6", "#10B981", "#F59E0B", "#8B5CF6", "#EF4444"]
    for col, clr in zip(FACTOR_COLUMNS, colors):
        ys_dir = [next(r["dir_spearman"] for r in ic_rows if r["factor"] == col and r["horizon"] == h) for h in HORIZONS]
        ys_vol = [next(r["vol_spearman"] for r in ic_rows if r["factor"] == col and r["horizon"] == h) for h in HORIZONS]
        ax1.plot(HORIZONS, ys_dir, marker="o", label=SHORT_NAMES[col], color=clr, linewidth=2)
        ax2.plot(HORIZONS, ys_vol, marker="o", label=SHORT_NAMES[col], color=clr, linewidth=2)
    ax1.axhline(0, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax2.axhline(0, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax1.set_title("Direction IC (Spearman vs Net Forward Return)", fontsize=10, fontweight="bold")
    ax2.set_title("Volatility IC (Spearman vs Forward Realized Vol)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Forward Horizon (Sessions)")
    ax2.set_xlabel("Forward Horizon (Sessions)")
    ax1.legend(fontsize=8, facecolor="#0F172B", edgecolor="#334155")
    ax2.legend(fontsize=8, facecolor="#0F172B", edgecolor="#334155")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "03_factor_ic_horizons.png", dpi=140, facecolor="#070D1B")
    plt.close(fig)

    # Plot 4: Yearly IC stability
    yrs = list(yearly_ic.keys())
    fig, ax = plt.subplots(figsize=(9.2, 4.0))
    _style_dark_ax(ax)
    x = np.arange(len(yrs))
    w = 0.15
    for idx, (col, clr) in enumerate(zip(FACTOR_COLUMNS, colors)):
        vals = [yearly_ic[y][col] for y in yrs]
        ax.bar(x + (idx - 2) * w, vals, width=w, label=SHORT_NAMES[col], color=clr)
    ax.axhline(0, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax.set_xticks(x, yrs)
    ax.set_title("Yearly Direction IC Stability (5-Session Net Return, RELIANCE.NS)", fontsize=11, fontweight="bold")
    ax.legend(ncol=5, fontsize=8, facecolor="#0F172B", edgecolor="#334155")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "04_yearly_factor_stability.png", dpi=140, facecolor="#070D1B")
    plt.close(fig)

    # Plot 5: Class distribution
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    _style_dark_ax(ax)
    cls_order = ["SELL", "HOLD", "BUY"]
    cls_vals = [rel_cls.get(k, 0) for k in cls_order]
    ax.bar(cls_order, cls_vals, color=["#EF4444", "#F59E0B", "#10B981"], width=0.52)
    for i, v in enumerate(cls_vals):
        ax.text(i, v + max(cls_vals) * 0.02, f"{v} ({v/total_lbl*100:.1f}%)", ha="center", color="#F8FAFC", fontsize=9, fontweight="bold")
    ax.set_title("Production 5-Session Target Class Distribution (RELIANCE.NS)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "05_target_class_distribution.png", dpi=140, facecolor="#070D1B")
    plt.close(fig)

    # Plot 6: Regime segmentation
    if regime_stats:
        regs = list(regime_stats.keys())
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
        for ax in (ax1, ax2):
            _style_dark_ax(ax)
        ax1.bar(regs, [regime_stats[r]["mean_fwd_net_5_pct"] for r in regs], color="#3B82F6")
        ax1.axhline(0, color="#94A3B8", linestyle="--", linewidth=0.9)
        ax1.set_title("Mean 5d Net Forward Return (%) by Regime", fontsize=10, fontweight="bold")
        ax2.bar(regs, [regime_stats[r]["mean_rv_5_pct"] for r in regs], color="#8B5CF6")
        ax2.set_title("Mean Forward 5d Realized Vol (%) by Regime", fontsize=10, fontweight="bold")
        fig.tight_layout()
        fig.savefig(PLOT_DIR / "06_regime_segmentation.png", dpi=140, facecolor="#070D1B")
        plt.close(fig)

    results = {
        "inventory": inventory,
        "factor_stats_reliance": factor_stats,
        "corr_pearson_reliance": corr_pearson.to_dict(),
        "corr_spearman_reliance": corr_spearman.to_dict(),
        "ic_horizons_reliance": ic_rows,
        "quantile_spreads_reliance_5d": quantile_spreads,
        "cross_stock_dir_ic_5d": cross_stock_ic,
        "cross_stock_vol_ic_5d": cross_stock_vol_ic,
        "yearly_dir_ic_5d_reliance": yearly_ic,
        "regime_segmentation_reliance": regime_stats,
        "target_audit_reliance": target_audit,
        "candidate_features_reliance": cand_rows,
    }
    (OUT_DIR / "eda_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("DONE: Saved eda_results.json and 6 plots under experiments/phase31_eda/.")


if __name__ == "__main__":
    main()
