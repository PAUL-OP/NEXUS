"""Historical Decision Explainability page (causal decision view + separate retrospective outcome)."""

import pandas as pd
import streamlit as st

from src.features.feature_pipeline import explain_factors


def render_explainability(features_df: pd.DataFrame, decisions_df: pd.DataFrame) -> None:
    """Inspect any historical trading session without leaking future outcomes into the decision view."""
    st.subheader("Historical Decision Explainability")
    if decisions_df.empty:
        st.info("No historical decisions available.")
        return

    available_dates = [d.strftime("%Y-%m-%d") for d in decisions_df.index]
    selected_date = st.selectbox("Select Trading Session", available_dates, index=len(available_dates) - 1)

    dt = pd.Timestamp(selected_date)
    dec_row = decisions_df.loc[dt]
    feat_row = features_df.loc[dt]

    st.markdown(f"### Decision Snapshot — `{selected_date}`")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Action", str(dec_row["action"]))
    c2.metric("Regime", str(dec_row["regime"]).upper())
    c3.metric("Adaptive Threshold", f"{float(dec_row['adaptive_threshold']):.3f}")
    c4.metric("Risk Status", str(dec_row["risk_status"]))

    st.markdown(
        f"**Probabilities:** BUY `{float(dec_row['prob_buy']):.1%}` | "
        f"HOLD `{float(dec_row['prob_hold']):.1%}` | SELL `{float(dec_row['prob_sell']):.1%}` "
        f"| **Disagreement:** `{float(dec_row['disagreement']):.4f}` | **Entropy:** `{float(dec_row['entropy']):.4f}`"
    )
    st.info(str(dec_row["reasoning"]))

    st.markdown("#### Five-Factor Values at Decision Time")
    factors = explain_factors(feat_row)
    st.dataframe(
        pd.DataFrame(
            [
                {"Factor": k, "Score": v["score"], "Interpretation": v["interpretation"]}
                for k, v in factors.items()
            ]
        ),
        use_container_width=True,
    )

    # Separate retrospective view so future outcomes are never mixed into the decision snapshot
    with st.expander("Retrospective Outcome (Post-Decision Inspection Only)"):
        pos = features_df.index.get_loc(dt)
        if pos + 6 < len(features_df):
            entry_open = float(features_df.iloc[pos + 1]["Open"])
            exit_open = float(features_df.iloc[pos + 6]["Open"])
            fwd_ret = (exit_open / entry_open - 1.0) * 100.0
            st.write(
                f"Next-session Open (`{features_df.index[pos + 1].strftime('%Y-%m-%d')}`): ₹{entry_open:,.2f} → "
                f"T+6 Open (`{features_df.index[pos + 6].strftime('%Y-%m-%d')}`): ₹{exit_open:,.2f} "
                f"(Gross 5-session move: `{fwd_ret:+.2f}%`)"
            )
        else:
            st.write("5-session forward outcome has not yet matured for this date.")
