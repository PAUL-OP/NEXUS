"""Phase 25: NEXUS v2 Generalization & Robustness Audit (Evaluation-Only)."""

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score

sys.path.insert(0, os.getcwd())

from src.backtesting.costs import compute_nse_delivery_cost
from src.data.preprocessing import preprocess_market_data
from src.features.feature_pipeline import build_features
from src.labels.target_generator import generate_forward_labels
from src.models.ensemble import NexusEnsemble
from src.risk.risk_monitor import RiskMonitor
from src.risk.stop_loss import check_stop_trigger, compute_initial_stop, update_trailing_stop
from src.utils.helpers import load_all_configs
from src.v2_research.quantile_estimator import MultiHorizonQuantileEstimator, pinball_loss
from src.v2_research.regime_classifier import V2_REGIME_NAMES, VolatilityRegimeClassifier, build_regime_targets
from src.v2_research.risk_controller import compute_dynamic_risk_adjustment


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def record_artifact_hashes(out_dir: Path) -> dict[str, str]:
    targets = [
        Path("config/settings.yaml"),
        Path("config/risk_config.yaml"),
        Path("config/model_config.yaml"),
        Path("models/checkpoints/v1_base/ensemble.joblib"),
        Path("models/v2_research/reliance_regime_classifier.joblib"),
        Path("models/v2_research/reliance_quantile_estimator.joblib"),
    ]
    hashes = {str(p).replace("\\", "/"): (sha256_file(p) if p.exists() else "MISSING") for p in targets}
    (out_dir / "artifact_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    return hashes


def compute_transition_metrics(y_prev: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Evaluate binary regime-transition detection (did regime change from t-1 to t?)."""
    actual_trans = (y_true != y_prev).astype(int)
    pred_trans = (y_pred != y_prev).astype(int)
    return {
        "actual_transition_rate_pct": round(float(actual_trans.mean() * 100.0), 2),
        "pred_transition_rate_pct": round(float(pred_trans.mean() * 100.0), 2),
        "precision": round(float(precision_score(actual_trans, pred_trans, zero_division=0)), 4),
        "recall": round(float(recall_score(actual_trans, pred_trans, zero_division=0)), 4),
        "f1": round(float(f1_score(actual_trans, pred_trans, zero_division=0)), 4),
    }


def _block_bootstrap_series(r: np.ndarray, blk: int = 10, n_boot: int = 1000, seed: int = 42) -> dict[str, list[float]]:
    n = len(r)
    rng = np.random.default_rng(seed)
    n_blk = int(np.ceil(n / blk))
    max_s = max(0, n - blk)
    nets, dds = [], []
    for _ in range(n_boot):
        starts = rng.integers(0, max_s + 1, size=n_blk) if max_s > 0 else np.zeros(n_blk, dtype=int)
        idx = np.concatenate([np.arange(s, min(s + blk, n)) for s in starts])[:n]
        curve = np.cumprod(1.0 + r[idx])
        nets.append((curve[-1] - 1.0) * 100.0)
        peaks = np.maximum.accumulate(np.insert(curve, 0, 1.0))[1:]
        dds.append(np.max((peaks - curve) / peaks) * 100.0)
    return {
        "net_return_95ci": [round(float(np.percentile(nets, 2.5)), 2), round(float(np.percentile(nets, 97.5)), 2)],
        "max_dd_95ci": [round(float(np.percentile(dds, 2.5)), 2), round(float(np.percentile(dds, 97.5)), 2)],
    }


def _load_stock(sym: str, nifty_raw: pd.DataFrame, vix_raw: pd.DataFrame) -> pd.DataFrame:
    slug = sym.replace(".NS", "").lower()
    raw_path = Path("data/raw/reliance_raw.csv") if sym == "RELIANCE.NS" else Path(f"data/cache/phase21/{slug}_raw.csv")
    stock_raw = pd.read_csv(raw_path, index_col="Date", parse_dates=True)
    merged, _ = preprocess_market_data(stock_raw, nifty_raw, vix_raw, save_outputs=False)
    feats = build_features(merged, save_output=False)
    return generate_forward_labels(feats)


def _current_regime_proxy(df: pd.DataFrame) -> np.ndarray:
    """Strictly causal current-day 5-class regime for the persistence baseline."""
    vp = df["volatility_percentile"].to_numpy()
    r5 = df["ROC_5"].to_numpy()
    return np.where(vp >= 0.80, 4, np.where(vp <= 0.20, 3, np.where(r5 > 0.01, 0, np.where(r5 < -0.01, 1, 2))))


def _simulate_risk_config(
    eval_df: pd.DataFrame,
    sigs: pd.Series,
    reg_preds: pd.DataFrame,
    q_preds: pd.DataFrame,
    baseline_width: float,
    cfg: dict[str, Any],
    use_regime: bool,
    use_uncertainty: bool,
    slippage_bps_override: float | None = None,
) -> dict[str, Any]:
    cost_cfg = json.loads(json.dumps(cfg["risk"]["costs"]))
    if slippage_bps_override is not None:
        cost_cfg["slippage_bps"] = slippage_bps_override
    slip = float(cost_cfg["slippage_bps"]) / 10000.0
    init_cap = float(cfg["risk"]["capital"]["initial_capital_inr"])
    atr_mult = 2.5
    max_hold = int(cfg["risk"]["position_sizing"]["max_holding_sessions"])

    cash = init_cap
    rm = RiskMonitor.from_config(cfg["risk"])
    pos: dict[str, Any] | None = None
    pending: dict[str, Any] | None = None
    trades = []
    eq_hist = []
    mults = []
    max_mult_seen = 0.0
    max_risk_budget_pct = 0.0

    for i in range(len(eval_df)):
        row = eval_df.iloc[i]
        dt = eval_df.index[i]
        o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        atr = float(row["ATR_14_raw"])
        prev_c = float(eval_df.iloc[i - 1]["Close"]) if i > 0 else o
        rm.start_new_session(cash + (pos["qty"] * prev_c if pos else 0.0))

        if pending is not None:
            if pending["side"] == "BUY" and pos is None:
                fill = o * (1.0 + slip)
                qty = pending["qty"]
                while qty > 0:
                    notional = qty * fill
                    cb = compute_nse_delivery_cost(notional, "BUY", cost_cfg)
                    if notional + cb.total_cost_with_slippage <= cash:
                        cash -= notional + cb.total_charges
                        pos = {"px": fill, "qty": qty, "stop": compute_initial_stop(fill, atr, atr_mult), "hi": max(fill, h), "ec": cb.total_charges, "hold": 0}
                        break
                    qty -= 1
            elif pending["side"] == "SELL" and pos is not None:
                fill = o * (1.0 - slip)
                notional = pos["qty"] * fill
                cb = compute_nse_delivery_cost(notional, "SELL", cost_cfg)
                cash += notional - cb.total_charges
                trades.append((notional - cb.total_charges) - (pos["px"] * pos["qty"] + pos["ec"]))
                pos = None
            pending = None

        if pos is not None:
            hit = check_stop_trigger(o, l, pos["stop"])
            if hit is not None:
                raw_s, _ = hit
                fill = raw_s * (1.0 - slip)
                notional = pos["qty"] * fill
                cb = compute_nse_delivery_cost(notional, "SELL", cost_cfg)
                cash += notional - cb.total_charges
                trades.append((notional - cb.total_charges) - (pos["px"] * pos["qty"] + pos["ec"]))
                pos = None
            else:
                pos["hi"] = max(pos["hi"], h)
                pos["stop"] = update_trailing_stop(pos["stop"], pos["hi"], atr, atr_mult)
                pos["hold"] += 1

        eq = cash + (pos["qty"] * c if pos else 0.0)
        st = rm.update(eq, dt.strftime("%Y-%m-%d"))
        eq_hist.append({"equity": eq, "qty": pos["qty"] if pos else 0, "close": c})

        if i == len(eval_df) - 1:
            continue
        sig = str(sigs.iloc[i])
        if pos is not None:
            if pos["hold"] >= max_hold or sig == "SELL" or not st["can_open_new_position"]:
                pending = {"side": "SELL"}
        elif sig == "BUY" and st["can_open_new_position"]:
            adj = compute_dynamic_risk_adjustment(
                predicted_regime=str(reg_preds.iloc[i]["pred_regime"]),
                interval_width_pct=float(q_preds.iloc[i]["interval_width"]),
                baseline_width_pct=baseline_width,
                equity=eq,
                available_cash=cash,
                entry_price=c,
                atr=atr,
                atr_multiplier=atr_mult,
                risk_per_trade_pct=0.005,
                current_drawdown=st["drawdown"],
                daily_loss_breached=st["daily_loss_breached"],
                risk_disabled=st["risk_disabled"],
                use_regime=use_regime,
                use_uncertainty=use_uncertainty,
            )
            max_mult_seen = max(max_mult_seen, adj.exposure_multiplier)
            if adj.eligible:
                planned_risk_pct = (adj.suggested_quantity * atr_mult * atr) / max(eq, 1.0)
                max_risk_budget_pct = max(max_risk_budget_pct, planned_risk_pct)
                pending = {"side": "BUY", "qty": adj.suggested_quantity}
                mults.append(adj.exposure_multiplier)

    eq_df = pd.DataFrame(eq_hist)
    eq_s = eq_df["equity"]
    d_rets = eq_s.pct_change().dropna()
    peaks = eq_s.cummax()
    return {
        "net_return_pct": round((float(eq_s.iloc[-1]) / init_cap - 1.0) * 100.0, 2),
        "max_dd_pct": round(float(((peaks - eq_s) / peaks).max() * 100.0), 2),
        "trades": len(trades),
        "win_rate_pct": round(float(np.mean([p > 0 for p in trades]) * 100.0), 2) if trades else 0.0,
        "exposure_pct": round(float(((eq_df["qty"] * eq_df["close"]) / eq_s).mean() * 100.0), 2),
        "avg_mult": round(float(np.mean(mults)), 3) if mults else 0.0,
        "max_mult_seen": round(max_mult_seen, 4),
        "max_planned_risk_pct": round(max_risk_budget_pct * 100.0, 4),
        "daily_rets": d_rets,
    }


def main() -> None:
    out_dir = Path("experiments/phase25")
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = record_artifact_hashes(out_dir)

    cfg = load_all_configs()
    nifty_raw = pd.read_csv("data/raw/nifty_raw.csv", index_col="Date", parse_dates=True)
    vix_raw = pd.read_csv("data/raw/indiavix_raw.csv", index_col="Date", parse_dates=True)
    basket = ["RELIANCE.NS", "HDFCBANK.NS", "INFY.NS", "TCS.NS", "ICICIBANK.NS"]
    eval_start = pd.Timestamp("2024-01-01")
    rng = np.random.default_rng(42)

    regime_comparison = {}
    quantile_audit = {h: [] for h in (1, 3, 5, 10)}
    configs_abcd = [
        ("A. Fixed Risk", False, False),
        ("B. Regime Only", True, False),
        ("C. Quantile Unc Only", False, True),
        ("D. Combined", True, True),
    ]
    daily_port = {name: {} for name, _, _ in configs_abcd}
    per_stock_risk = {}
    cost_stress_risk = {}

    for sym in basket:
        lab = _load_stock(sym, nifty_raw, vix_raw)
        dev_df = lab[(lab["warmup_complete"]) & (lab.index <= pd.Timestamp("2025-12-26"))].sort_index()
        eval_df = dev_df[dev_df.index >= eval_start].copy()

        # --- Regime Classifier vs Baselines ---
        reg_df = build_regime_targets(dev_df, horizon=5)
        reg_tr = reg_df[reg_df["v2_reg_target"].notna() & (pd.to_datetime(reg_df["v2_reg_maturity"]) < eval_start)]
        reg_ev = reg_df[reg_df["v2_reg_target"].notna() & (reg_df.index >= eval_start)]

        reg_clf = VolatilityRegimeClassifier(seed=42).fit(reg_tr)
        reg_pred_full = reg_clf.predict_proba_df(eval_df)
        reg_pred_ev = reg_clf.predict_proba_df(reg_ev)

        y_true = reg_ev["v2_reg_target"].astype(int).to_numpy()
        y_phase24 = reg_pred_ev["pred_regime_code"].to_numpy()
        y_persist = _current_regime_proxy(reg_ev)
        maj_cls = int(reg_tr["v2_reg_target"].mode().iloc[0])
        y_majority = np.full_like(y_true, maj_cls)
        y_random = rng.integers(0, 5, size=len(y_true))

        def _cls_stats(yp: np.ndarray) -> dict[str, Any]:
            return {
                "acc_pct": round(float(accuracy_score(y_true, yp) * 100.0), 2),
                "bal_acc_pct": round(float(balanced_accuracy_score(y_true, yp) * 100.0), 2),
                "macro_f1": round(float(f1_score(y_true, yp, average="macro", zero_division=0)), 4),
            }

        regime_comparison[sym] = {
            "n_eval": int(len(y_true)),
            "random": _cls_stats(y_random),
            "majority_class": {**_cls_stats(y_majority), "majority_name": V2_REGIME_NAMES[maj_cls]},
            "persistence_baseline": _cls_stats(y_persist),
            "phase24_classifier": _cls_stats(y_phase24),
            "transition_detection": compute_transition_metrics(y_persist, y_true, y_phase24),
        }

        # --- Quantile Estimator Conditional Coverage ---
        q_est = MultiHorizonQuantileEstimator().fit(dev_df, eval_start=eval_start)
        for h in (1, 3, 5, 10):
            adj_open = eval_df["Adj Open"] if "Adj Open" in eval_df.columns else eval_df["Open"]
            y_ser = ((adj_open.shift(-(1 + h)) / adj_open.shift(-1)) - 1.0) * 100.0
            valid = y_ser.notna()
            sub = eval_df.loc[valid]
            yt = y_ser.loc[valid].to_numpy()
            qp = q_est.predict_horizon(sub, h)
            lo, med, hi, w = qp["q_low"].to_numpy(), qp["q_median"].to_numpy(), qp["q_high"].to_numpy(), qp["interval_width"].to_numpy()
            cov = (yt >= lo) & (yt <= hi)
            under = yt < lo
            over = yt > hi
            rho, _ = spearmanr(w, np.abs(yt - med))

            # Conditional coverage by year & volatility regime
            cov_2024 = float(cov[sub.index.year == 2024].mean() * 100.0) if (sub.index.year == 2024).any() else 0.0
            cov_2025 = float(cov[sub.index.year == 2025].mean() * 100.0) if (sub.index.year == 2025).any() else 0.0
            vp = sub["volatility_percentile"].to_numpy()
            cov_low_vol = float(cov[vp <= 0.25].mean() * 100.0) if (vp <= 0.25).any() else 0.0
            cov_high_vol = float(cov[vp >= 0.75].mean() * 100.0) if (vp >= 0.75).any() else 0.0

            quantile_audit[h].append(
                {
                    "stock": sym,
                    "n": int(len(yt)),
                    "coverage_pct": round(float(cov.mean() * 100.0), 2),
                    "undercov_pct": round(float(under.mean() * 100.0), 2),
                    "overcov_pct": round(float(over.mean() * 100.0), 2),
                    "mean_width_pct": round(float(w.mean()), 3),
                    "median_width_pct": round(float(np.median(w)), 3),
                    "pinball_q10": round(pinball_loss(yt, lo, 0.10), 4),
                    "pinball_q50": round(pinball_loss(yt, med, 0.50), 4),
                    "pinball_q90": round(pinball_loss(yt, hi, 0.90), 4),
                    "width_vs_err_rho": round(float(rho), 4) if np.isfinite(rho) else 0.0,
                    "cov_2024_pct": round(cov_2024, 2),
                    "cov_2025_pct": round(cov_2025, 2),
                    "cov_low_vol_pct": round(cov_low_vol, 2),
                    "cov_high_vol_pct": round(cov_high_vol, 2),
                }
            )

        # --- Risk Controller A/B/C/D ---
        init_hist = dev_df[dev_df["target"].notna() & (pd.to_datetime(dev_df["label_maturity_date"]) < eval_start)]
        sp0 = int(len(init_hist) * 0.80)
        cal0 = init_hist.iloc[sp0:]
        tr0 = init_hist.iloc[:sp0]
        tr0 = tr0[pd.to_datetime(tr0["label_maturity_date"]) < cal0.index.min()]
        sig_ens = NexusEnsemble(cfg["model"]).fit(tr0, val_df=cal0, calibrate=True)
        pr = sig_ens.predict_with_uncertainty(eval_df)
        p_arr = pr[["prob_sell", "prob_hold", "prob_buy"]].to_numpy()
        sigs = pd.Series(
            np.where((p_arr.argmax(axis=1) == 2) & (p_arr.max(axis=1) >= 0.40), "BUY", np.where((p_arr.argmax(axis=1) == 0) & (p_arr.max(axis=1) >= 0.40), "SELL", "HOLD")),
            index=eval_df.index,
        )
        base_w = float(q_est.predict_horizon(reg_tr, 5)["interval_width"].median())
        q_p5 = q_est.predict_horizon(eval_df, 5)

        per_stock_risk[sym] = {}
        for name, ur, uu in configs_abcd:
            sim = _simulate_risk_config(eval_df, sigs, reg_pred_full, q_p5, base_w, cfg, ur, uu)
            daily_port[name][sym] = sim.pop("daily_rets")
            per_stock_risk[sym][name] = sim

        if sym == "RELIANCE.NS":
            for slp in (5.0, 15.0, 25.0):
                cost_stress_risk[f"{slp}bps"] = {
                    name: {
                        k: v
                        for k, v in _simulate_risk_config(eval_df, sigs, reg_pred_full, q_p5, base_w, cfg, ur, uu, slippage_bps_override=slp).items()
                        if k != "daily_rets"
                    }
                    for name, ur, uu in configs_abcd
                }

    # Aggregate equal-weight portfolio bootstrap (1,000 resamples, B=10)
    portfolio_summary = []
    for name, _, _ in configs_abcd:
        dr_df = pd.DataFrame(daily_port[name]).dropna()
        port_r = dr_df.mean(axis=1).to_numpy()
        curve = np.cumprod(1.0 + port_r)
        peaks = np.maximum.accumulate(np.insert(curve, 0, 1.0))[1:]
        portfolio_summary.append(
            {
                "config": name,
                "net_return_pct": round(float((curve[-1] - 1.0) * 100.0), 2),
                "max_dd_pct": round(float(np.max((peaks - curve) / peaks) * 100.0), 2),
                "total_trades": int(sum(per_stock_risk[s][name]["trades"] for s in basket)),
                "mean_exposure_pct": round(float(np.mean([per_stock_risk[s][name]["exposure_pct"] for s in basket])), 2),
                "max_mult_seen": round(float(max(per_stock_risk[s][name]["max_mult_seen"] for s in basket)), 4),
                "max_planned_risk_pct": round(float(max(per_stock_risk[s][name]["max_planned_risk_pct"] for s in basket)), 4),
                "b10_bootstrap": _block_bootstrap_series(port_r, blk=10, n_boot=1000),
            }
        )

    out = {
        "data_label": "PREVIOUSLY EXAMINED VALIDATION DATA (2024-2025, NOT untouched OOS)",
        "artifact_hashes": hashes,
        "regime_comparison": regime_comparison,
        "quantile_audit": quantile_audit,
        "portfolio_summary": portfolio_summary,
        "per_stock_risk": per_stock_risk,
        "cost_stress_reliance": cost_stress_risk,
    }
    (out_dir / "phase25_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved Phase 25 results to experiments/phase25/phase25_results.json")


if __name__ == "__main__":
    main()
