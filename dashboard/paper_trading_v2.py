"""Monitoring Dashboard Tab — v2 Prospective Paper Trading (Simulation Only)."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.utils.helpers import load_yaml_config
from src.v2_research.paper_trading import config_sha256


def render_paper_trading_v2() -> None:
    """Display prospective paper-trading status, frozen model hash, and decision logs."""
    st.warning("PROSPECTIVE PAPER TRADING (SIMULATION ONLY) — No live broker integration. No real orders are executed.")

    cfg_path = Path("config/paper_trading_v2.yaml")
    cfg = load_yaml_config("config/paper_trading_v2.yaml") if cfg_path.exists() else {}
    log_path = Path(cfg.get("artifacts", {}).get("log_dir", "data/paper_trading_v2")) / "decisions.jsonl"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model Version", str(cfg.get("model_version", "N/A")))
    c2.metric("Regime Sizing", "OFF (Research Log Only)" if not cfg.get("risk_sizing", {}).get("use_regime_for_sizing", False) else "ON")
    c3.metric("Quantile Sizing", "ON" if cfg.get("risk_sizing", {}).get("use_quantile_for_sizing", True) else "OFF")
    c4.metric("Config SHA-256", config_sha256()[:12] + "...")

    st.markdown(
        f"**Frozen Universe:** `{', '.join(cfg.get('universe', []))}` | "
        f"**Hard Limits:** `0.5%` risk/trade, `1.0×` max mult, `1.5%` daily lock, `8%` max DD lock."
    )

    if not log_path.exists() or log_path.stat().st_size == 0:
        st.info("No prospective paper-trading decisions recorded yet. Start logging post-2026 daily observations into `data/paper_trading_v2/decisions.jsonl`.")
        return

    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    st.metric("Logged Prospective Decisions", len(df))
    st.dataframe(
        df[
            [
                "market_date",
                "symbol",
                "data_status",
                "entry_signal",
                "final_action",
                "risk_multiplier",
                "planned_quantity",
                "planned_risk_pct",
                "predicted_regime_research_only",
                "rejection_reason",
            ]
        ],
        use_container_width=True,
    )
