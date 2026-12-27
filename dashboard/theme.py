"""Centralized deep-navy financial terminal theme matching the NEXUS mockup."""

import streamlit as st


def inject_nexus_theme() -> None:
    """Apply clean dark-navy CSS, electric-blue accents, and compact card styling."""
    st.markdown(
        """
        <style>
        /* App background & typography */
        .stApp {
            background: radial-gradient(circle at 20% 0%, #0E1B3A 0%, #070D1B 55%);
            color: #E6EDF7;
        }
        .block-container {
            padding-top: 2.6rem;
            padding-bottom: 1.0rem;
            padding-left: 1.35rem;
            padding-right: 1.35rem;
            max-width: 100% !important;
        }
        /* Keep Streamlit toolbar visible without colliding with header */
        header[data-testid="stHeader"] {
            background: transparent;
            height: 2.4rem;
        }
        /* Sidebar styling (~14% of 1440px viewport) */
        section[data-testid="stSidebar"] {
            background-color: #0B1224;
            border-right: 1px solid rgba(59, 130, 246, 0.16);
            min-width: 196px !important;
            max-width: 216px !important;
            width: 14.5vw !important;
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 0.8rem;
            padding-left: 0.65rem;
            padding-right: 0.65rem;
        }
        section[data-testid="stSidebar"] .stRadio > label {
            display: none;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            padding: 0.5rem 0.7rem;
            border-radius: 8px;
            margin-bottom: 3px;
            font-size: 0.92rem;
            transition: background 0.15s ease;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background: rgba(37, 99, 235, 0.16);
        }
        /* Bordered container cards: clean breathing room, balanced height */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(15, 23, 43, 0.90);
            border: 1px solid rgba(59, 130, 246, 0.22) !important;
            border-radius: 14px !important;
            padding: 0.85rem 1.05rem !important;
        }
        div[data-testid="stVerticalBlock"] {
            gap: 0.68rem;
        }
        /* Metric polish */
        div[data-testid="stMetric"] {
            background: rgba(11, 18, 36, 0.55);
            border: 1px solid rgba(59, 130, 246, 0.16);
            border-radius: 10px;
            padding: 0.65rem 0.85rem;
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 0.84rem;
            color: #94A3B8;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.48rem;
            font-weight: 700;
            color: #F1F5F9;
        }
        /* Primary buttons */
        .stButton > button {
            border-radius: 9px;
            font-weight: 600;
            font-size: 0.95rem;
            padding: 0.5rem 0.9rem;
            border: 1px solid rgba(59, 130, 246, 0.38);
            background: rgba(37, 99, 235, 0.18);
            color: #E6EDF7;
        }
        .stButton > button:hover {
            background: #2563EB;
            border-color: #3B82F6;
            color: #FFFFFF;
        }
        .stButton > button[kind="primary"] {
            background: #2563EB;
            border-color: #3B82F6;
            color: #FFFFFF;
        }
        /* Custom pills & badges */
        .nexus-pill {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            border: 1px solid rgba(59, 130, 246, 0.28);
            background: rgba(15, 23, 43, 0.92);
            color: #CBD5E1;
        }
        .nexus-pill-green {
            background: rgba(16, 185, 129, 0.15);
            border-color: rgba(16, 185, 129, 0.48);
            color: #34D399;
        }
        .nexus-pill-amber {
            background: rgba(245, 158, 11, 0.15);
            border-color: rgba(245, 158, 11, 0.48);
            color: #FBBF24;
        }
        .nexus-pill-red {
            background: rgba(239, 68, 68, 0.15);
            border-color: rgba(239, 68, 68, 0.48);
            color: #F87171;
        }
        .nexus-pill-purple {
            background: rgba(139, 92, 246, 0.15);
            border-color: rgba(139, 92, 246, 0.48);
            color: #C4B5FD;
        }
        .nexus-decision-banner {
            border-radius: 999px;
            padding: 0.85rem 1.4rem;
            text-align: center;
            font-size: 2.15rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            margin: 0.45rem 0 0.95rem 0;
        }
        .nexus-kv {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.56rem 0;
            border-bottom: 1px solid rgba(148, 163, 184, 0.12);
            font-size: 0.96rem;
        }
        .nexus-kv:last-child { border-bottom: none; }
        .nexus-muted { color: #94A3B8; font-size: 0.88rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )
