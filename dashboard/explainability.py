"""Historical Decision Explainability, Signal Replay & Unified SHAP/LIME XAI Panel."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from dashboard.decision_card import render_decision_explanation

P37_JSON = Path("experiments/phase37_lime/phase37_results.json")
P36_PLOTS = Path("experiments/phase36_shap/plots")
P37_PLOTS = Path("experiments/phase37_lime/plots")


def extract_top_contributors(weights: dict[str, float], k: int = 3) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Return top-k positive and top-k negative feature attributions sorted by magnitude."""
    pos = sorted([(f, float(v)) for f, v in weights.items() if float(v) > 0], key=lambda kv: kv[1], reverse=True)[:k]
    neg = sorted([(f, float(v)) for f, v in weights.items() if float(v) < 0], key=lambda kv: kv[1])[:k]
    return pos, neg


def _render_xai_panel() -> None:
    """Compact SHAP + LIME inspection panel (raw model outputs only; never alters production decisions)."""
    st.markdown("---")
    st.markdown("#### Unified XAI Audit — SHAP vs LIME (Raw Model Outputs Only)")
    if not P37_JSON.exists():
        st.info("Post-hoc SHAP/LIME artifacts not found locally (`experiments/phase37_lime/phase37_results.json`).")
        return

    try:
        p37 = json.loads(P37_JSON.read_text(encoding="utf-8"))
        local_map = p37.get("local_explanations", {})
    except Exception:
        st.warning("Could not load saved SHAP/LIME JSON artifact.")
        return

    models = list(local_map.keys())
    if not models:
        st.info("No saved local XAI explanations available.")
        return

    c1, c2, c3 = st.columns(3)
    model_name = c1.selectbox("XAI Model (RELIANCE.NS)", models, index=0, key="xai_model_select")
    class_names = list(local_map[model_name].keys())
    pred_class = c2.selectbox("Inspected Class", class_names, index=min(2, len(class_names) - 1), key="xai_class_select")
    entry = local_map[model_name][pred_class]
    c3.metric("Representative Date", str(entry.get("date", "N/A")))

    st.caption(
        f"**Output Scale:** `{entry.get('output_scale', 'raw')}` — Explains **raw model outputs only**, "
        "NOT post-hoc calibrated probabilities, uncertainty gates, or risk-engine locks. No causal claims."
    )

    m1, m2, m3 = st.columns(3)
    agree = float(entry.get("rank_agreement_spearman", 0.0))
    stab = float(entry.get("seed_stability_spearman", 0.0))
    m1.metric("SHAP vs LIME Agreement (ρ)", f"{agree:+.3f}")
    m2.metric("LIME 5-Seed Stability (ρ)", f"{stab:.3f}")
    m3.metric("Perturbations In [-1, 1]", f"{p37.get('perturbation_in_bounds_pct', 'N/A')}%")

    lime_w = entry.get("lime_weights", {})
    shap_w = entry.get("shap_values", {})
    pos_s, neg_s = extract_top_contributors(shap_w, k=3)
    pos_l, neg_l = extract_top_contributors(lime_w, k=3)

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**SHAP — Top Positive / Negative**")
        st.dataframe(
            pd.DataFrame(
                [{"Direction": "+", "Feature": f, "SHAP": round(v, 5)} for f, v in pos_s]
                + [{"Direction": "-", "Feature": f, "SHAP": round(v, 5)} for f, v in neg_s]
            ),
            width="stretch",
        )
    with t2:
        st.markdown("**LIME — Top Positive / Negative**")
        st.dataframe(
            pd.DataFrame(
                [{"Direction": "+", "Feature": f, "LIME": round(v, 5)} for f, v in pos_l]
                + [{"Direction": "-", "Feature": f, "LIME": round(v, 5)} for f, v in neg_l]
            ),
            width="stretch",
        )

    if agree < 0.75:
        st.caption(
            "**Why SHAP & LIME disagree slightly here:** Discretized LIME fits a local linear surrogate to "
            "`predict_proba` via Gaussian perturbations, whereas tree SHAP explains exact tree `output_margin` paths."
        )
    else:
        st.caption(
            "**Agreement note:** SHAP and LIME closely agree on the local feature ranking for this class."
        )

    with st.expander("Advanced XAI Plots (SHAP & LIME)"):
        p_files = [
            P36_PLOTS / "01_global_shap_buy_comparison.png",
            P36_PLOTS / "02_local_xgb_buy_last_session.png",
            P36_PLOTS / "03_xgb_buy_dependence_top_feature.png",
            P37_PLOTS / "01_lime_shap_agreement_and_stability.png",
            P37_PLOTS / "02_xgb_buy_lime_vs_shap_local.png",
        ]
        found = [p for p in p_files if p.exists()]
        if not found:
            st.caption("No saved XAI plots found.")
        else:
            for pf in found:
                st.image(str(pf), caption=pf.name)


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
        _render_xai_panel()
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

            if trades_df is not None and not trades_df.empty and pos + 1 < len(features_df):
                next_dt = features_df.index[pos + 1].strftime("%Y-%m-%d")
                matched = trades_df[trades_df["entry_date"].astype(str) == next_dt]
                if not matched.empty:
                    st.markdown("**Recorded Simulated Trade Entered Next Session:**")
                    st.dataframe(matched, width="stretch")
                else:
                    st.caption("No simulated trade entered on the next session (`T+1`) for this decision date.")
        else:
            st.write("Feature snapshot unavailable for retrospective inspection.")

    _render_xai_panel()
