"""Reusable Decision Explainability Component derived strictly from actual outputs."""

from typing import Any

import pandas as pd
import streamlit as st

from src.features.feature_pipeline import explain_factors


def evaluate_decision_gates(
    dec_row: pd.Series,
    model_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate actual model probabilities, uncertainty limits, and risk status without hardcoded examples."""
    prob_buy = float(dec_row["prob_buy"])
    prob_hold = float(dec_row["prob_hold"])
    prob_sell = float(dec_row["prob_sell"])
    disagreement = float(dec_row["disagreement"])
    entropy = float(dec_row["entropy"])
    threshold = float(dec_row["adaptive_threshold"])
    risk_status = str(dec_row["risk_status"])
    action = str(dec_row["action"])

    max_disagreement = float(model_cfg["uncertainty"]["max_disagreement"])
    max_entropy = float(model_cfg["uncertainty"]["max_normalized_entropy"])

    max_prob = max(prob_buy, prob_hold, prob_sell)
    top_class = max(
        [("BUY", prob_buy), ("HOLD", prob_hold), ("SELL", prob_sell)],
        key=lambda item: item[1],
    )[0]

    disagreement_ok = disagreement <= max_disagreement
    entropy_ok = entropy <= max_entropy
    confidence_ok = max_prob >= threshold
    risk_ok = risk_status.upper() == "ACTIVE"

    rejection_reasons: list[str] = []
    if action == "HOLD":
        if not risk_ok:
            rejection_reasons.append(f"Risk gate locked/inactive (`{risk_status}`).")
        if not confidence_ok:
            rejection_reasons.append(
                f"Top probability `{max_prob:.3f}` ({top_class}) < adaptive threshold `{threshold:.3f}`."
            )
        if not disagreement_ok:
            rejection_reasons.append(
                f"Ensemble disagreement `{disagreement:.4f}` > limit `{max_disagreement:.4f}`."
            )
        if not entropy_ok:
            rejection_reasons.append(
                f"Normalized entropy `{entropy:.4f}` > limit `{max_entropy:.4f}`."
            )
        if not rejection_reasons and top_class == "HOLD":
            rejection_reasons.append(f"Ensemble favors HOLD (`{prob_hold:.1%}`).")

    return {
        "action": action,
        "top_class": top_class,
        "max_prob": max_prob,
        "prob_buy": prob_buy,
        "prob_hold": prob_hold,
        "prob_sell": prob_sell,
        "disagreement": disagreement,
        "max_disagreement": max_disagreement,
        "disagreement_ok": disagreement_ok,
        "entropy": entropy,
        "max_entropy": max_entropy,
        "entropy_ok": entropy_ok,
        "threshold": threshold,
        "confidence_ok": confidence_ok,
        "risk_status": risk_status,
        "risk_ok": risk_ok,
        "rejection_reasons": rejection_reasons,
    }


def render_decision_explanation(
    date_label: str,
    dec_row: pd.Series,
    feat_row: pd.Series | None,
    model_cfg: dict[str, Any],
    show_factors: bool = True,
) -> None:
    """Render a consistent, causal explanation card from actual model outputs."""
    gates = evaluate_decision_gates(dec_row, model_cfg)
    st.markdown(f"#### Decision Explanation — `{date_label}`")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final Decision", gates["action"], f"Top class: {gates['top_class']}")
    c2.metric("Adaptive Threshold", f"{gates['threshold']:.3f}", "PASS" if gates["confidence_ok"] else "REJECT")
    c3.metric(
        "Disagreement",
        f"{gates['disagreement']:.4f}",
        f"{'PASS' if gates['disagreement_ok'] else 'REJECT'} (limit {gates['max_disagreement']:.2f})",
    )
    c4.metric("Risk-Gate Status", gates["risk_status"], "OPEN" if gates["risk_ok"] else "LOCKED")

    st.markdown(
        f"**Ensemble Probabilities:** BUY `{gates['prob_buy']:.1%}` · HOLD `{gates['prob_hold']:.1%}` · "
        f"SELL `{gates['prob_sell']:.1%}` | **Entropy:** `{gates['entropy']:.4f}` "
        f"({'PASS' if gates['entropy_ok'] else 'REJECT'}, limit `{gates['max_entropy']:.3f}`) | "
        f"**Regime:** `{str(dec_row['regime']).upper()}`"
    )

    if gates["rejection_reasons"]:
        st.warning("**Trade Rejection / HOLD Reasons:** " + " · ".join(gates["rejection_reasons"]))
    st.info(f"**Recorded Engine Reasoning:** {dec_row['reasoning']}")

    if show_factors and feat_row is not None:
        factors = explain_factors(feat_row)
        st.dataframe(
            pd.DataFrame(
                [
                    {"Factor": k, "Score": round(float(v["score"]), 3), "Assessment": v["interpretation"]}
                    for k, v in factors.items()
                ]
            ),
            use_container_width=True,
        )
        st.caption(
            "Factor assessments are normalized market **indicators** from day `T` close (not causal SHAP/XGBoost attributions)."
        )
