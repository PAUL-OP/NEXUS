"""Reproducible benchmark, ablation, and final unseen test runner for NEXUS Trade."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.backtesting.engine import BacktestResult, run_backtest
from src.features.feature_pipeline import FACTOR_COLUMNS
from src.labels.target_generator import chronological_split_with_purge, generate_forward_labels
from src.models.ensemble import NexusEnsemble
from src.models.model_registry import load_model_version, save_model_version
from src.models.xgboost_model import MODEL_FEATURES
from src.utils.helpers import ensure_directories, get_project_root, load_all_configs
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _result_to_summary(res: BacktestResult) -> dict[str, Any]:
    return {
        "strategy": res.strategy_name,
        "metrics": res.metrics,
        "cost_breakdown": res.cost_breakdown,
        "risk_breach_log": res.risk_breach_log,
    }


def run_all_experiments(save_reports: bool = True) -> dict[str, Any]:
    """Run benchmarks, ablation studies (A-E), and factor-removal ablations on the unseen test set."""
    cfg = load_all_configs()
    root = get_project_root()
    proc_dir = root / cfg["settings"]["data"]["processed_dir"]
    rep_dir = root / cfg["settings"]["data"]["reports_dir"]
    ensure_directories([rep_dir])

    feats = pd.read_csv(proc_dir / "features.csv", index_col="Date", parse_dates=True)
    labeled = generate_forward_labels(feats)
    train_df, val_df, test_df = chronological_split_with_purge(labeled)

    # Load or train v1_base ensemble (trained strictly on train_df + calibrated on val_df)
    try:
        base_ens, _ = load_model_version("v1_base")
    except FileNotFoundError:
        base_ens = NexusEnsemble(cfg["model"]).fit(train_df, val_df=val_df, calibrate=True)
        save_model_version(
            base_ens,
            version="v1_base",
            training_start=train_df.index.min().strftime("%Y-%m-%d"),
            training_end=train_df.index.max().strftime("%Y-%m-%d"),
            validation_metrics=base_ens.training_metrics,
        )

    # History available prior to test set for expanding monthly retraining
    dev_history = labeled[labeled.index < test_df.index.min()].copy()

    # 1. Benchmarks & Architecture Ablations (A-E) on Unseen Test Set
    experiments = [
        ("Buy & Hold (RELIANCE.NS)", "buy_and_hold", None, False),
        ("Exp A: Weighted 5-Factor Baseline", "baseline", None, False),
        ("Exp B: Static XGBoost", "static_xgb", base_ens, False),
        ("Exp C: XGBoost + Uncertainty", "xgb_uncertainty", base_ens, False),
        ("Exp D: XGBoost + Uncertainty + Regime", "xgb_regime", base_ens, False),
        ("Exp E: Full NEXUS System", "full_nexus", base_ens, True),
    ]

    ablation_summaries: list[dict[str, Any]] = []
    equity_curves: dict[str, pd.Series] = {}
    full_nexus_res: BacktestResult | None = None

    for name, mode, ens, retrain in experiments:
        logger.info("Running %s on unseen test set (%d sessions)...", name, len(test_df))
        res = run_backtest(
            test_df,
            strategy_mode=mode,
            strategy_name=name,
            ensemble=ens,
            history_for_retrain=dev_history if retrain else None,
            retrain_monthly=retrain,
            configs=cfg,
        )
        ablation_summaries.append(_result_to_summary(res))
        equity_curves[name] = res.equity_curve["equity"]
        if mode == "full_nexus":
            full_nexus_res = res

    # 2. Five Factor-Removal Ablations on Unseen Test Set
    factor_removal_summaries: list[dict[str, Any]] = []
    for drop_factor in FACTOR_COLUMNS:
        kept_features = [f for f in MODEL_FEATURES if f != drop_factor]
        sub_ens = NexusEnsemble(cfg["model"], feature_cols=kept_features).fit(
            train_df, val_df=val_df, calibrate=True
        )
        name = f"Without {drop_factor.replace('factor_', '')}"
        res = run_backtest(
            test_df,
            strategy_mode="full_nexus",
            strategy_name=name,
            ensemble=sub_ens,
            retrain_monthly=False,
            configs=cfg,
        )
        factor_removal_summaries.append(_result_to_summary(res))

    output = {
        "splits": {
            "train": {
                "start": train_df.index.min().strftime("%Y-%m-%d"),
                "end": train_df.index.max().strftime("%Y-%m-%d"),
                "sessions": int(len(train_df)),
            },
            "validation": {
                "start": val_df.index.min().strftime("%Y-%m-%d"),
                "end": val_df.index.max().strftime("%Y-%m-%d"),
                "sessions": int(len(val_df)),
            },
            "unseen_test": {
                "start": test_df.index.min().strftime("%Y-%m-%d"),
                "end": test_df.index.max().strftime("%Y-%m-%d"),
                "sessions": int(len(test_df)),
            },
        },
        "architecture_ablation": ablation_summaries,
        "factor_removal_ablation": factor_removal_summaries,
    }

    if save_reports and full_nexus_res is not None:
        with (rep_dir / "experiment_results.json").open("w", encoding="utf-8") as handle:
            json.dump(output, handle, indent=2)

        full_nexus_res.equity_curve.to_csv(rep_dir / "nexus_equity_curve.csv", index=True)
        full_nexus_res.decisions_log.to_csv(rep_dir / "nexus_decisions.csv", index=True)
        pd.DataFrame([t.__dict__ for t in full_nexus_res.trades]).to_csv(
            rep_dir / "nexus_trades.csv", index=False
        )
        pd.DataFrame(equity_curves).to_csv(rep_dir / "benchmark_equity_curves.csv", index=True)
        logger.info("Saved all backtest & ablation reports to %s", rep_dir)

    return output


if __name__ == "__main__":
    summary = run_all_experiments(save_reports=True)
    print("\n=== ARCHITECTURE ABLATION (UNSEEN TEST) ===")
    for item in summary["architecture_ablation"]:
        m = item["metrics"]
        print(
            f"{item['strategy']:38s} | Net: {m['total_net_return_pct']:+6.2f}% | "
            f"MaxDD: {m['max_drawdown_pct']:5.2f}% | Sharpe: {m['sharpe_ratio']:6.3f} | "
            f"Trades: {m['total_trades']:3d} | WinRate: {m['win_rate_pct']:5.1f}%"
        )
    print("\n=== FACTOR-REMOVAL ABLATION (UNSEEN TEST) ===")
    for item in summary["factor_removal_ablation"]:
        m = item["metrics"]
        print(
            f"{item['strategy']:38s} | Net: {m['total_net_return_pct']:+6.2f}% | "
            f"MaxDD: {m['max_drawdown_pct']:5.2f}% | Sharpe: {m['sharpe_ratio']:6.3f} | "
            f"Trades: {m['total_trades']:3d} | WinRate: {m['win_rate_pct']:5.1f}%"
        )
