"""NEXUS Trade — Adaptive Five-Factor Trading Intelligence Terminal."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.adaptation import render_adaptation
from dashboard.backtest import render_backtest
from dashboard.explainability import render_explainability
from dashboard.factors import render_factors
from dashboard.overview import render_overview
from dashboard.paper_trading_v2 import render_paper_trading_v2
from dashboard.predictions import render_predictions
from dashboard.risk import render_risk
from dashboard.risk_intelligence_v2 import render_risk_intelligence_v2
from dashboard.stock_terminal import render_stock_terminal
from dashboard.trade_simulator_ui import render_trade_simulator
from src.models.model_registry import list_model_versions
from src.utils.helpers import get_project_root, load_all_configs


@st.cache_data(show_spinner=False)
def load_pipeline_artifacts() -> dict:
    """Load processed features, backtest outputs, quality report, and model metadata."""
    root = get_project_root()
    proc_dir = root / "data" / "processed"
    rep_dir = root / "data" / "reports"

    features_df = pd.read_csv(proc_dir / "features.csv", index_col="Date", parse_dates=True)
    decisions_df = (
        pd.read_csv(rep_dir / "nexus_decisions.csv", index_col="Date", parse_dates=True)
        if (rep_dir / "nexus_decisions.csv").exists()
        else pd.DataFrame()
    )
    equity_df = (
        pd.read_csv(rep_dir / "nexus_equity_curve.csv", index_col="Date", parse_dates=True)
        if (rep_dir / "nexus_equity_curve.csv").exists()
        else pd.DataFrame()
    )
    bench_eq_df = (
        pd.read_csv(rep_dir / "benchmark_equity_curves.csv", index_col="Date", parse_dates=True)
        if (rep_dir / "benchmark_equity_curves.csv").exists()
        else pd.DataFrame()
    )
    trades_df = (
        pd.read_csv(rep_dir / "nexus_trades.csv")
        if (rep_dir / "nexus_trades.csv").exists()
        else pd.DataFrame()
    )
    quality_report = (
        json.loads((rep_dir / "data_quality_report.json").read_text(encoding="utf-8"))
        if (rep_dir / "data_quality_report.json").exists()
        else {}
    )
    exp_results = (
        json.loads((rep_dir / "experiment_results.json").read_text(encoding="utf-8"))
        if (rep_dir / "experiment_results.json").exists()
        else {}
    )
    return {
        "features": features_df,
        "decisions": decisions_df,
        "equity": equity_df,
        "bench_eq": bench_eq_df,
        "trades": trades_df,
        "quality": quality_report,
        "experiments": exp_results,
    }


def main() -> None:
    st.set_page_config(
        page_title="NEXUS Trade | Adaptive Five-Factor Trading Intelligence",
        page_icon="📈",
        layout="wide",
    )
    configs = load_all_configs()
    data = load_pipeline_artifacts()
    model_versions = list_model_versions()

    st.title("NEXUS Trade — Adaptive Five-Factor Trading Intelligence")
    st.caption("NSE Daily Historical Simulation (RELIANCE.NS) | XGBoost Ensemble + Uncertainty + Dual Adaptation")

    nexus_metrics = {}
    for item in data["experiments"].get("architecture_ablation", []):
        if "Full NEXUS" in item.get("strategy", ""):
            nexus_metrics = item.get("metrics", {})
            break

    tabs = st.tabs(
        [
            "Overview",
            "Five Factors",
            "AI Decision & Uncertainty",
            "Adaptive Intelligence",
            "Risk Management",
            "Backtest & Ablation",
            "Explainability",
            "Stock Terminal",
            "Trade Simulator",
            "v2 Risk Intelligence (Experimental)",
            "v2 Prospective Paper Trading",
        ]
    )

    with tabs[0]:
        render_overview(data["features"], data["decisions"], data["equity"], data["quality"], model_versions)
    with tabs[1]:
        render_factors(data["features"])
    with tabs[2]:
        render_predictions(data["decisions"], configs["model"])
    with tabs[3]:
        render_adaptation(data["decisions"], data["trades"], model_versions)
    with tabs[4]:
        render_risk(data["equity"], configs["risk"], nexus_metrics)
    with tabs[5]:
        render_backtest(
            data["bench_eq"],
            data["equity"],
            data["trades"],
            data["experiments"],
            decisions_df=data["decisions"],
            model_versions=model_versions,
        )
    with tabs[6]:
        render_explainability(
            data["features"],
            data["decisions"],
            model_cfg=configs["model"],
            trades_df=data["trades"],
        )
    with tabs[7]:
        render_stock_terminal(data["features"], data["decisions"])
    with tabs[8]:
        render_trade_simulator()
    with tabs[9]:
        render_risk_intelligence_v2()
    with tabs[10]:
        render_paper_trading_v2()


if __name__ == "__main__":
    main()
