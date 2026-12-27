"""Phase 33 — Volatility-Aware Risk Management (strictly experimental, zero production edits).

Compares:
1. Horizon study (5, 10, 20 sessions) with strict maturity-purged chronological splits.
2. Feature sets (F_A_base5, F_F_minus_vol_press, F_G_vol_focused).
3. Five conservative risk-management variants across all 5 NSE stocks using identical
   recorded trade signals (production RELIANCE.NS + research 4 stocks), exact NSE delivery
   costs, gap-down handling, 0.50% max risk/trade, 1.50% daily lock, and 8.00% max DD lock.
4. Sequential historical shadow-replay log for RELIANCE.NS (explicitly NOT live paper trading).
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from experiments.phase31_eda.run_eda_signal_audit import STOCKS, compute_candidate_features
from src.backtesting.costs import compute_nse_delivery_cost
from src.features.feature_pipeline import FACTOR_COLUMNS
from src.utils.helpers import load_yaml_config

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "phase33_vol_risk"
PLOT_DIR = OUT_DIR / "plots"
SEED = 42

DECISION_PATHS = {
    "RELIANCE.NS": ROOT / "data" / "reports" / "nexus_decisions.csv",
    "HDFCBANK.NS": ROOT / "data" / "reports" / "multi_stock_research" / "hdfcbank_decisions.csv",
    "INFY.NS": ROOT / "data" / "reports" / "multi_stock_research" / "infy_decisions.csv",
    "TCS.NS": ROOT / "data" / "reports" / "multi_stock_research" / "tcs_decisions.csv",
    "ICICIBANK.NS": ROOT / "data" / "reports" / "multi_stock_research" / "icicibank_decisions.csv",
}

F_A = list(FACTOR_COLUMNS)
F_F = [c for c in FACTOR_COLUMNS if c != "factor_volume_pressure"]
F_G = ["factor_volatility", "factor_market_regime", "cand_range_pct", "cand_vix_chg_5"]


def _prepare_frame(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="Date", parse_dates=True).sort_index()
    cands = compute_candidate_features(df)
    out = pd.concat([df, cands], axis=1)
    cl = out["Adj Close"] if "Adj Close" in out.columns else out["Close"]
    ret = cl.pct_change()
    out["hist_rv_20"] = ret.rolling(20, min_periods=10).std() * np.sqrt(252)
    idx_ser = pd.Series(out.index, index=out.index)
    for h in [5, 10, 20]:
        out[f"fwd_rv_{h}"] = ret.shift(-1).rolling(h).std().shift(-(h - 1)) * np.sqrt(252)
        out[f"mat_date_{h}"] = idx_ser.shift(-h)
    return out


def _purged_split(df: pd.DataFrame, mat_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = df.sort_index()
    cut = int(len(s) * 0.70)
    ev = s.iloc[cut:].copy()
    if ev.empty:
        return s.iloc[:0], ev
    ev_start = ev.index[0]
    tr_pool = s.iloc[:cut].copy()
    mat = pd.to_datetime(tr_pool[mat_col])
    return tr_pool[mat < ev_start].copy(), ev


def _fit_ridge(tr: pd.DataFrame, fcols: list[str], target_col: str) -> Pipeline:
    pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0))])
    pipe.fit(tr[fcols].values, tr[target_col].values)
    return pipe


def _simulate_risk_variant(
    df: pd.DataFrame,
    dec_df: pd.DataFrame,
    ridge_preds: pd.Series,
    train_rv_median: float,
    variant: str,
    cost_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run controlled backtest with identical entry/exit signals and hard risk invariants."""
    initial_cap = 100_000.0
    cash = initial_cap
    slip = float(cost_cfg.get("slippage_bps", 5.0)) / 10000.0
    max_risk_pct = 0.005  # hard 0.50% ceiling
    daily_lock_pct = 0.015
    max_dd_lock_pct = 0.08
    max_hold = 7

    pos: dict[str, Any] | None = None
    pending: dict[str, Any] | None = None
    peak_eq = initial_cap
    dd_locked = False
    eq_curve: list[float] = []
    exposed_days = 0
    trade_nets: list[float] = []
    stop_exits = 0
    gap_loss_inr = 0.0
    size_notionals: list[float] = []

    common_dates = df.index.intersection(dec_df.index)
    for i, dt in enumerate(common_dates):
        row = df.loc[dt]
        drow = dec_df.loc[dt]
        o_px, h_px, l_px, c_px = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        atr = float(row["ATR_14_raw"]) if "ATR_14_raw" in row and pd.notna(row["ATR_14_raw"]) else 20.0
        prev_c = float(df.loc[common_dates[i - 1], "Close"]) if i > 0 else o_px
        day_start_eq = cash + (pos["qty"] * prev_c if pos else 0.0)

        # 1. Execute pending order at Open
        exited_today = False
        if pending is not None:
            if pending["side"] == "BUY" and pos is None:
                fill = o_px * (1.0 + slip)
                qty = pending["qty"]
                while qty > 0:
                    cb = compute_nse_delivery_cost(qty * fill, "BUY", cost_cfg)
                    if qty * fill + cb.total_charges <= cash:
                        cash -= qty * fill + cb.total_charges
                        pos = {
                            "qty": qty,
                            "entry_fill": fill,
                            "entry_cost": cb.total_charges,
                            "stop": fill - pending["stop_mult"] * atr,
                            "stop_mult": pending["stop_mult"],
                            "high_water": fill,
                            "days": 0,
                        }
                        size_notionals.append(qty * fill)
                        break
                    qty -= 1
            elif pending["side"] == "SELL" and pos is not None:
                fill = o_px * (1.0 - slip)
                cb = compute_nse_delivery_cost(pos["qty"] * fill, "SELL", cost_cfg)
                net = pos["qty"] * (fill - pos["entry_fill"]) - pos["entry_cost"] - cb.total_charges
                cash += pos["qty"] * fill - cb.total_charges
                trade_nets.append(net / initial_cap)
                pos = None
                exited_today = True
            pending = None

        # 2. Check intraday / gap stop-loss
        if pos is not None:
            pos["days"] += 1
            hit_gap = o_px <= pos["stop"]
            hit_intra = (not hit_gap) and (l_px <= pos["stop"])
            if hit_gap or hit_intra:
                exit_base = o_px if hit_gap else pos["stop"]
                fill = exit_base * (1.0 - slip)
                cb = compute_nse_delivery_cost(pos["qty"] * fill, "SELL", cost_cfg)
                net = pos["qty"] * (fill - pos["entry_fill"]) - pos["entry_cost"] - cb.total_charges
                cash += pos["qty"] * fill - cb.total_charges
                trade_nets.append(net / initial_cap)
                stop_exits += 1
                if hit_gap and net < 0:
                    gap_loss_inr += abs(net)
                pos = None
                exited_today = True
            else:
                pos["high_water"] = max(pos["high_water"], h_px)
                pos["stop"] = max(pos["stop"], pos["high_water"] - pos["stop_mult"] * atr)
                if pos["days"] >= max_hold:
                    pending = {"side": "SELL"}

        if pos is not None:
            exposed_days += 1

        eq = cash + (pos["qty"] * c_px if pos else 0.0)
        peak_eq = max(peak_eq, eq)
        dd = (peak_eq - eq) / peak_eq if peak_eq > 0 else 0.0
        if dd >= max_dd_lock_pct:
            dd_locked = True
        daily_loss = (day_start_eq - eq) / day_start_eq if day_start_eq > 0 else 0.0
        can_open = (not dd_locked) and (daily_loss < daily_lock_pct) and (not exited_today)
        eq_curve.append(eq)

        # 3. Map volatility -> conservative risk multiplier (<= 1.0) & stop multiplier
        hist_rv = float(row["hist_rv_20"]) if pd.notna(row["hist_rv_20"]) else train_rv_median
        pred_rv = float(ridge_preds.get(dt, train_rv_median))
        atr_pct = float(row.get("volatility_percentile", 0.5))
        if not np.isfinite(atr_pct):
            atr_pct = 0.5

        risk_mult = 1.0
        stop_mult = 2.0
        if variant == "V2_HistRV20_Size":
            ratio = train_rv_median / max(hist_rv, 1e-4)
            risk_mult = float(np.clip(ratio, 0.40, 1.00))
        elif variant == "V3_Ridge_Size":
            ratio = train_rv_median / max(pred_rv, 1e-4)
            risk_mult = float(np.clip(ratio, 0.40, 1.00))
        elif variant == "V4_Ridge_SizeAndStop":
            ratio = train_rv_median / max(pred_rv, 1e-4)
            risk_mult = float(np.clip(ratio, 0.40, 1.00))
            if pred_rv > train_rv_median * 1.15:
                stop_mult = 2.5
        elif variant == "V5_ATRPct_Size":
            # High percentile -> lower risk, never > 1.0
            risk_mult = float(np.clip(1.0 - 0.5 * max(0.0, atr_pct - 0.5) * 2.0, 0.45, 1.00))

        # 4. Schedule next-session signal from recorded action
        act = str(drow["action"])
        if act == "BUY" and pos is None and can_open and i < len(common_dates) - 1:
            risk_budget = eq * max_risk_pct * risk_mult
            stop_dist = max(stop_mult * atr, 1e-4)
            qty = min(
                math.floor(risk_budget / stop_dist),
                math.floor((cash * 0.95) / max(c_px, 1e-4)),
            )
            if qty > 0:
                pending = {"side": "BUY", "qty": int(qty), "stop_mult": stop_mult}
        elif act == "SELL" and pos is not None and i < len(common_dates) - 1:
            pending = {"side": "SELL"}

    eq_arr = np.asarray(eq_curve) if eq_curve else np.asarray([initial_cap])
    peaks = np.maximum.accumulate(eq_arr)
    max_dd = float(np.max((peaks - eq_arr) / peaks) * 100.0)
    net_ret = float((eq_arr[-1] / initial_cap - 1.0) * 100.0)
    arr_t = np.asarray(trade_nets)
    wins = arr_t[arr_t > 0].sum() if len(arr_t) else 0.0
    losses = abs(arr_t[arr_t < 0].sum()) if len(arr_t) else 0.0
    pf = float(wins / losses) if losses > 0 else (99.9 if wins > 0 else 0.0)
    return {
        "variant": variant,
        "net_return_pct": round(net_ret, 3),
        "max_dd_pct": round(max_dd, 3),
        "profit_factor": round(pf, 3),
        "trades": int(len(arr_t)),
        "avg_trade_net_pct": round(float(arr_t.mean() * 100.0), 3) if len(arr_t) else 0.0,
        "exposure_pct": round(float(exposed_days / max(len(common_dates), 1) * 100.0), 2),
        "avg_notional_inr": round(float(np.mean(size_notionals)), 2) if size_notionals else 0.0,
        "stop_exits": int(stop_exits),
        "gap_loss_inr": round(float(gap_loss_inr), 2),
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

    cost_cfg = load_yaml_config("config/risk_config.yaml")["costs"]
    frames = {sym: _prepare_frame(p) for sym, p in STOCKS.items() if p.exists()}

    # --- Phase 1: Horizon Comparison (5, 10, 20 sessions) ---
    horizon_rows: list[dict[str, Any]] = []
    for h in [5, 10, 20]:
        tcol, mcol = f"fwd_rv_{h}", f"mat_date_{h}"
        for sym, df in frames.items():
            sub = df[df["warmup_complete"].astype(bool) & df[tcol].notna()].dropna(subset=F_A + ["hist_rv_20"])
            tr, ev = _purged_split(sub, mcol)
            Xtr, ytr = tr[F_A].values, tr[tcol].values
            Xev, yev = ev[F_A].values, ev[tcol].values
            models = {
                "Baseline_TrainMean": np.full_like(yev, ytr.mean()),
                "Baseline_HistRV20": ev["hist_rv_20"].values,
                "Ridge": _fit_ridge(tr, F_A, tcol).predict(Xev),
                "RandomForestReg": RandomForestRegressor(n_estimators=120, max_depth=5, min_samples_leaf=8, random_state=SEED, n_jobs=1).fit(Xtr, ytr).predict(Xev),
                "XGBRegressor": xgb.XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.5, random_state=SEED, verbosity=0).fit(Xtr, ytr).predict(Xev),
            }
            for mname, pred in models.items():
                pred = np.clip(pred, 0.0, None)
                sp = spearmanr(pred, yev)[0] if np.std(pred) > 0 else 0.0
                horizon_rows.append({
                    "horizon": h, "stock": sym, "model": mname, "n_train": len(tr), "n_eval": len(ev),
                    "mae": round(float(mean_absolute_error(yev, pred)), 4),
                    "rmse": round(float(np.sqrt(mean_squared_error(yev, pred))), 4),
                    "r2": round(float(r2_score(yev, pred)), 4),
                    "spearman": round(float(sp), 4),
                })

    df_h = pd.DataFrame(horizon_rows)
    agg_h = df_h.groupby(["horizon", "model"])[["mae", "rmse", "r2", "spearman"]].mean().round(4).reset_index()

    # --- Phase 2: Feature Set Comparison (Ridge across horizons) ---
    fset_rows: list[dict[str, Any]] = []
    for fname, fcols in [("F_A_base5", F_A), ("F_F_minus_vol_press", F_F), ("F_G_vol_focused", F_G)]:
        for h in [5, 10, 20]:
            tcol, mcol = f"fwd_rv_{h}", f"mat_date_{h}"
            for sym, df in frames.items():
                sub = df[df["warmup_complete"].astype(bool) & df[tcol].notna()].dropna(subset=fcols)
                tr, ev = _purged_split(sub, mcol)
                pred = np.clip(_fit_ridge(tr, fcols, tcol).predict(ev[fcols].values), 0.0, None)
                sp = spearmanr(pred, ev[tcol].values)[0] if np.std(pred) > 0 else 0.0
                fset_rows.append({
                    "feature_set": fname, "horizon": h, "stock": sym,
                    "mae": round(float(mean_absolute_error(ev[tcol].values, pred)), 4),
                    "rmse": round(float(np.sqrt(mean_squared_error(ev[tcol].values, pred))), 4),
                    "r2": round(float(r2_score(ev[tcol].values, pred)), 4),
                    "spearman": round(float(sp), 4),
                })
    agg_fs = pd.DataFrame(fset_rows).groupby(["horizon", "feature_set"])[["mae", "rmse", "r2", "spearman"]].mean().round(4).reset_index()

    # --- Phase 3 & 4: 5-Variant Risk Management Walk-Forward Across All 5 Stocks ---
    variants = ["V1_FixedATR", "V2_HistRV20_Size", "V3_Ridge_Size", "V4_Ridge_SizeAndStop", "V5_ATRPct_Size"]
    wf_rows: list[dict[str, Any]] = []
    shadow_rows: list[dict[str, Any]] = []

    for sym, df in frames.items():
        dpath = DECISION_PATHS[sym]
        if not dpath.exists():
            continue
        dec_df = pd.read_csv(dpath, index_col="Date", parse_dates=True).sort_index()
        eval_start = dec_df.index[0]

        # Fit Ridge (F_G_vol_focused, 5d RV) strictly on data matured BEFORE eval_start
        eligible = df[df["warmup_complete"].astype(bool) & df["fwd_rv_5"].notna()].dropna(subset=F_G)
        mat = pd.to_datetime(eligible["mat_date_5"])
        tr_strict = eligible[mat < eval_start]
        if len(tr_strict) < 100:
            continue
        ridge_model = _fit_ridge(tr_strict, F_G, "fwd_rv_5")
        rv_med = float(tr_strict["fwd_rv_5"].median())

        pred_df = df.loc[df.index.intersection(dec_df.index)].dropna(subset=F_G)
        ridge_preds = pd.Series(
            np.clip(ridge_model.predict(pred_df[F_G].values), 0.01, 2.0),
            index=pred_df.index,
        )

        for v in variants:
            res = _simulate_risk_variant(df, dec_df, ridge_preds, rv_med, v, cost_cfg)
            wf_rows.append({"stock": sym, **res})

        if sym == "RELIANCE.NS":
            for dt in pred_df.index:
                pred_v = float(ridge_preds.loc[dt])
                hist_v = float(df.loc[dt, "hist_rv_20"]) if pd.notna(df.loc[dt, "hist_rv_20"]) else rv_med
                real_v = float(df.loc[dt, "fwd_rv_5"]) if pd.notna(df.loc[dt, "fwd_rv_5"]) else np.nan
                rmult = float(np.clip(rv_med / max(pred_v, 1e-4), 0.40, 1.00))
                smult = 2.5 if pred_v > rv_med * 1.15 else 2.0
                shadow_rows.append({
                    "Date": dt.strftime("%Y-%m-%d"),
                    "mode": "HISTORICAL_REPLAY_NOT_LIVE",
                    "model_version": "ridge_f_g_5d_exp",
                    "hist_rv20_forecast": round(hist_v, 4),
                    "ridge_5d_forecast": round(pred_v, 4),
                    "realized_5d_rv": round(real_v, 4) if np.isfinite(real_v) else "",
                    "hyp_risk_mult": round(rmult, 3),
                    "hyp_stop_mult": smult,
                })

    df_wf = pd.DataFrame(wf_rows)
    agg_wf = df_wf.groupby("variant")[["net_return_pct", "max_dd_pct", "profit_factor", "trades", "avg_trade_net_pct", "exposure_pct", "stop_exits", "gap_loss_inr"]].mean().round(3).reset_index()

    # Paired bootstrap on V3 - V1 and V4 - V1 across stocks (net return & max DD)
    rng = np.random.default_rng(SEED)
    piv_ret = df_wf.pivot(index="stock", columns="variant", values="net_return_pct")
    piv_dd = df_wf.pivot(index="stock", columns="variant", values="max_dd_pct")
    paired: dict[str, Any] = {}
    for cand in ["V2_HistRV20_Size", "V3_Ridge_Size", "V4_Ridge_SizeAndStop", "V5_ATRPct_Size"]:
        d_ret = (piv_ret[cand] - piv_ret["V1_FixedATR"]).values
        d_dd = (piv_dd[cand] - piv_dd["V1_FixedATR"]).values
        paired[cand] = {
            "mean_diff_net_ret_pct": round(float(d_ret.mean()), 3),
            "mean_diff_max_dd_pct": round(float(d_dd.mean()), 3),
            "stocks_better_dd": int((d_dd < 0).sum()),
            "stocks_better_ret": int((d_ret > 0).sum()),
            "boot_dd_95_ci": [
                round(float(np.percentile([rng.choice(d_dd, len(d_dd), replace=True).mean() for _ in range(1000)], 2.5)), 3),
                round(float(np.percentile([rng.choice(d_dd, len(d_dd), replace=True).mean() for _ in range(1000)], 97.5)), 3),
            ],
        }

    # Save shadow replay CSV
    pd.DataFrame(shadow_rows).to_csv(OUT_DIR / "shadow_replay_reliance.csv", index=False)

    # Save 2 dark-mode plots
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    _style_ax(ax)
    for m, clr in [("Baseline_HistRV20", "#EF4444"), ("Baseline_TrainMean", "#F59E0B"), ("Ridge", "#10B981"), ("RandomForestReg", "#3B82F6"), ("XGBRegressor", "#8B5CF6")]:
        sub = agg_h[agg_h["model"] == m]
        ax.plot(sub["horizon"], sub["mae"], marker="o", label=m, color=clr, linewidth=2)
    ax.set_xticks([5, 10, 20])
    ax.set_xlabel("Forward Horizon (Sessions)")
    ax.set_ylabel("MAE (Annualized Vol)")
    ax.set_title("Phase 33 — Realized Volatility MAE by Horizon (5-Stock Mean)", fontsize=11, fontweight="bold")
    ax.legend(facecolor="#0F172B", edgecolor="#334155", fontsize=8.5)
    fig.tight_layout(); fig.savefig(PLOT_DIR / "01_horizon_mae_comparison.png", dpi=140, facecolor="#070D1B"); plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))
    _style_ax(ax1); _style_ax(ax2)
    ax1.bar(agg_wf["variant"], agg_wf["net_return_pct"], color=["#10B981" if v >= 0 else "#EF4444" for v in agg_wf["net_return_pct"]])
    ax1.axhline(0, color="#94A3B8", linestyle="--")
    ax1.set_title("Mean Net Return % (5 Stocks)", fontsize=10, fontweight="bold")
    ax1.tick_params(axis="x", rotation=22)
    ax2.bar(agg_wf["variant"], agg_wf["max_dd_pct"], color="#3B82F6")
    ax2.set_title("Mean Max Drawdown % (Lower Better)", fontsize=10, fontweight="bold")
    ax2.tick_params(axis="x", rotation=22)
    fig.tight_layout(); fig.savefig(PLOT_DIR / "02_risk_variants_net_and_dd.png", dpi=140, facecolor="#070D1B"); plt.close(fig)

    results = {
        "horizon_mean": agg_h.to_dict(orient="records"),
        "feature_set_mean": agg_fs.to_dict(orient="records"),
        "walkforward_per_stock": wf_rows,
        "walkforward_mean": agg_wf.to_dict(orient="records"),
        "paired_vs_fixed": paired,
        "shadow_replay_rows": len(shadow_rows),
    }
    (OUT_DIR / "phase33_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== HORIZON MEAN (5 Stocks) ===")
    print(agg_h.to_string(index=False))
    print("\n=== FEATURE SET MEAN (Ridge, 5 Stocks) ===")
    print(agg_fs.to_string(index=False))
    print("\n=== RISK VARIANTS MEAN (5 Stocks) ===")
    print(agg_wf.to_string(index=False))
    print("\n=== PAIRED VS V1_FixedATR ===")
    print(json.dumps(paired, indent=2))


if __name__ == "__main__":
    main()
