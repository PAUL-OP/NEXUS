"""NEXUS Trade — Minimal Demo-First Financial Terminal (Sidebar Navigation)."""

import json

import pandas as pd
import streamlit as st

from dashboard.adaptation import render_adaptation
from dashboard.backtest import render_backtest
from dashboard.explainability import render_explainability
from dashboard.factors import render_factors
from dashboard.info_pages import render_about_page, render_settings_page
from dashboard.overview_minimal import render_minimal_overview
from dashboard.paper_trading_v2 import render_paper_trading_v2
from dashboard.predictions import render_predictions
from dashboard.risk import render_risk
from dashboard.risk_intelligence_v2 import render_risk_intelligence_v2
from dashboard.stock_terminal import render_stock_terminal
from dashboard.theme import inject_nexus_theme
from dashboard.trade_simulator_ui import render_trade_simulator
from src.models.model_registry import list_model_versions
from src.utils.helpers import get_project_root, load_all_configs

NAV_PAGES = [
    "Overview",
    "Stock Terminal",
    "Trade Simulator",
    "Backtesting",
    "Model Performance",
    "Risk Analytics",
    "Historical Replay",
    "Settings",
    "About",
]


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
        page_title="NEXUS Trade | Smarter Trading. Lower Risk.",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_nexus_theme()

    configs = load_all_configs()
    data = load_pipeline_artifacts()
    model_versions = list_model_versions()

    nexus_metrics = {}
    for item in data["experiments"].get("architecture_ablation", []):
        if "Full NEXUS" in item.get("strategy", ""):
            nexus_metrics = item.get("metrics", {})
            break

    # Sidebar branding & navigation (matching minimal mockup)
    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.25rem 0 0.85rem 0;">
              <div style="font-size:1.35rem;font-weight:900;color:#3B82F6;letter-spacing:-0.02em;">N &nbsp;<span style="color:#F8FAFC;">NEXUS Trade</span></div>
              <div class="nexus-muted" style="margin-top:0.15rem;">AI-Powered Trading Intelligence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if "nav_page" not in st.session_state:
            st.session_state["nav_page"] = "Overview"
        selected_page = st.radio(
            "Navigation",
            NAV_PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.caption("Historical Simulation Only · Frozen `v1_base` · No Live Orders")

    # Dedicated page routing (all backend views preserved)
    if selected_page == "Overview":
        render_minimal_overview(data["features"], data["decisions"], data["experiments"], configs["model"])
    elif selected_page == "Stock Terminal":
        t1, t2 = st.tabs(["Stock Terminal", "Five Factors"])
        with t1:
            render_stock_terminal(data["features"], data["decisions"])
        with t2:
            render_factors(data["features"])
    elif selected_page == "Trade Simulator":
        render_trade_simulator()
    elif selected_page == "Backtesting":
        render_backtest(
            data["bench_eq"],
            data["equity"],
            data["trades"],
            data["experiments"],
            decisions_df=data["decisions"],
            model_versions=model_versions,
        )
    elif selected_page == "Model Performance":
        t1, t2 = st.tabs(["AI Decision & Uncertainty", "Adaptive Intelligence"])
        with t1:
            render_predictions(data["decisions"], configs["model"])
        with t2:
            render_adaptation(data["decisions"], data["trades"], model_versions)
    elif selected_page == "Risk Analytics":
        t1, t2, t3 = st.tabs(
            ["Production Risk", "v2 Risk Intelligence (Experimental)", "v2 Prospective Paper Trading"]
        )
        with t1:
            render_risk(data["equity"], configs["risk"], nexus_metrics)
        with t2:
            render_risk_intelligence_v2()
        with t3:
            render_paper_trading_v2()
    elif selected_page == "Historical Replay":
        render_explainability(
            data["features"],
            data["decisions"],
            model_cfg=configs["model"],
            trades_df=data["trades"],
        )
    elif selected_page == "Settings":
        render_settings_page(configs, data["features"], model_versions)
    elif selected_page == "About":
        render_about_page()


if __name__ == "__main__":
    main()
