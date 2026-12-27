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
        header[data-testid="stHeader"] {
            background: transparent;
        }
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 1.8rem;
            max-width: 1400px;
        }
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #0B1224;
            border-right: 1px solid rgba(59, 130, 246, 0.16);
        }
        section[data-testid="stSidebar"] .stRadio > label {
            display: none;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            padding: 0.45rem 0.75rem;
            border-radius: 8px;
            margin-bottom: 2px;
            transition: background 0.15s ease;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background: rgba(37, 99, 235, 0.14);
        }
        /* Bordered container cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(15, 23, 43, 0.88);
            border: 1px solid rgba(59, 130, 246, 0.20) !important;
            border-radius: 14px !important;
            padding: 0.85rem 1.05rem !important;
        }
        /* Metric polish */
        div[data-testid="stMetric"] {
            background: rgba(11, 18, 36, 0.55);
            border: 1px solid rgba(59, 130, 246, 0.14);
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 0.78rem;
            color: #94A3B8;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.28rem;
            font-weight: 700;
            color: #F1F5F9;
        }
        /* Primary buttons */
        .stButton > button {
            border-radius: 8px;
            font-weight: 600;
            border: 1px solid rgba(59, 130, 246, 0.35);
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
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            border: 1px solid rgba(59, 130, 246, 0.25);
            background: rgba(15, 23, 43, 0.9);
            color: #CBD5E1;
        }
        .nexus-pill-green {
            background: rgba(16, 185, 129, 0.14);
            border-color: rgba(16, 185, 129, 0.45);
            color: #34D399;
        }
        .nexus-pill-amber {
            background: rgba(245, 158, 11, 0.14);
            border-color: rgba(245, 158, 11, 0.45);
            color: #FBBF24;
        }
        .nexus-pill-red {
            background: rgba(239, 68, 68, 0.14);
            border-color: rgba(239, 68, 68, 0.45);
            color: #F87171;
        }
        .nexus-pill-purple {
            background: rgba(139, 92, 246, 0.14);
            border-color: rgba(139, 92, 246, 0.45);
            color: #C4B5FD;
        }
        .nexus-decision-banner {
            border-radius: 999px;
            padding: 0.55rem 1.2rem;
            text-align: center;
            font-size: 1.55rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            margin: 0.35rem 0 0.75rem 0;
        }
        .nexus-kv {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.38rem 0;
            border-bottom: 1px solid rgba(148, 163, 184, 0.10);
            font-size: 0.88rem;
        }
        .nexus-kv:last-child { border-bottom: none; }
        .nexus-muted { color: #94A3B8; font-size: 0.82rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )
