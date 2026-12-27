"""Historical Decision Explainability & Signal Replay (zero look-ahead in decision view)."""

from typing import Any
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.decision_card import render_decision_explanation


def render_explainability(
    features_df: pd.DataFrame,
    decisions_df: pd.DataFrame,
    model_cfg: dict[str, Any] | None = None,
    trades_df: pd.DataFrame | None = None,
) -> None:
    """Inspect any historical trading session without leaking future outcomes into the decision view."""
    st.subheader("Historical Decision Explainability & Signal Replay")
    if decisions_df.empty:
        st.warning("No recorded historical decision log available. Replay cannot be generated without real records.")
        return

    available_dates = [d.strftime("%Y-%m-%d") for d in decisions_df.index]
    selected_date = st.selectbox("Select Recorded Trading Session", available_dates, index=len(available_dates) - 1)
    st.caption(
        f"Replay uses **recorded** historical decisions only (`{available_dates[0]}` to `{available_dates[-1]}`, "
        f"`{len(available_dates)}` sessions). Predictions are never regenerated using future data."
    )

    dt = pd.Timestamp(selected_date)
    dec_row = decisions_df.loc[dt]
    feat_row = features_df.loc[dt] if dt in features_df.index else None

    if feat_row is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Day T Close", f"₹{float(feat_row['Close']):,.2f}")
        m2.metric("Day T Range", f"₹{float(feat_row['Low']):,.2f} – ₹{float(feat_row['High']):,.2f}")
        m3.metric("Volume", f"{int(feat_row['Volume']):,}" if "Volume" in feat_row and pd.notna(feat_row["Volume"]) else "N/A")
        m4.metric("Recorded Equity", f"₹{float(dec_row['equity']):,.2f}")

    if model_cfg is not None:
        render_decision_explanation(selected_date, dec_row, feat_row, model_cfg, show_factors=True)
    else:
        st.info(str(dec_row["reasoning"]))

    # Separate retrospective view so future outcomes are never mixed into the decision snapshot
    with st.expander("Retrospective Outcome (Post-Decision Inspection Only — Not Used by Decision Engine)"):
        if dt in features_df.index:
            pos = features_df.index.get_loc(dt)
            if pos + 6 < len(features_df):
                entry_dt = features_df.index[pos + 1].strftime("%Y-%m-%d")
                exit_dt = features_df.index[pos + 6].strftime("%Y-%m-%d")
                entry_open = float(features_df.iloc[pos + 1]["Open"])
                exit_open = float(features_df.iloc[pos + 6]["Open"])
                fwd_ret = (exit_open / entry_open - 1.0) * 100.0
                st.write(
                    f"Next-session Open (`{entry_dt}`): ₹{entry_open:,.2f} → "
                    f"T+6 Open (`{exit_dt}`): ₹{exit_open:,.2f} "
                    f"(Gross 5-session move: `{fwd_ret:+.2f}%` before costs)"
                )
            else:
                st.write("5-session forward outcome has not yet matured for this date.")

            # Show actual recorded simulated trade if one entered on T+1
            if trades_df is not None and not trades_df.empty and pos + 1 < len(features_df):
                next_dt = features_df.index[pos + 1].strftime("%Y-%m-%d")
                matched = trades_df[trades_df["entry_date"].astype(str) == next_dt]
                if not matched.empty:
                    st.markdown("**Recorded Simulated Trade Entered Next Session:**")
                    st.dataframe(matched, use_container_width=True)
                else:
                    st.caption("No simulated trade entered on the next session (`T+1`) for this decision date.")
        else:
            st.write("Feature snapshot unavailable for retrospective inspection.")

    # Optional post-hoc XAI comparison expander (raw outputs only, never alters decisions)
    p37_path = Path("experiments/phase37_lime/phase37_results.json")
    if p37_path.exists():
        with st.expander("Local XAI Audit: LIME vs SHAP (Raw Model Outputs Only)"):
            p37 = json.loads(p37_path.read_text(encoding="utf-8"))
            st.caption(
                f"Post-hoc audit on `RELIANCE.NS` — explains **raw model outputs**, not calibrated probabilities or risk locks. "
                f"Gaussian perturbation in-bounds `[-1, 1]`: `{p37.get('perturbation_in_bounds_pct', 'N/A')}%`."
            )
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**LIME vs SHAP Rank Agreement (Mean ρ)**")
                st.json(p37.get("agreement_mean_spearman", {}))
            with c2:
                st.markdown("**LIME 5-Seed Stability (Mean ρ)**")
                st.json(p37.get("stability_5seed_mean_spearman", {}))

