"""Unified White + Blue Aviation Predictive Intelligence design system and Plotly styling."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

PALETTE = {
    "bg_main": "#F4F8FD",
    "bg_card": "#FFFFFF",
    "primary_blue": "#2563EB",
    "dark_navy": "#142B4A",
    "secondary_blue": "#60A5FA",
    "light_blue": "#E8F1FF",
    "text_primary": "#172B4D",
    "text_secondary": "#64748B",
    "border": "#DCE6F2",
    "healthy": "#16A36A",
    "healthy_bg": "#ECFDF5",
    "warning": "#E5A000",
    "warning_bg": "#FFFBEB",
    "critical": "#DC3545",
    "critical_bg": "#FEF2F2",
}

CHART_PALETTE = ["#142B4A", "#2563EB", "#60A5FA", "#93C5FD", "#64748B"]

AVIATION_LOGO_SVG = (
    '<svg width="42" height="42" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="Turbofan Logo">'
    '<rect width="40" height="40" rx="10" fill="#E8F1FF" stroke="#DCE6F2" stroke-width="1.2"/>'
    '<circle cx="20" cy="20" r="11" stroke="#142B4A" stroke-width="2"/>'
    '<circle cx="20" cy="20" r="3.2" fill="#2563EB"/>'
    '<path d="M20 9.5C22.5 13 22.5 15.8 20 16.8C17.5 15.8 17.5 13 20 9.5Z" fill="#2563EB"/>'
    '<path d="M30.5 20C27 22.5 24.2 22.5 23.2 20C24.2 17.5 27 17.5 30.5 20Z" fill="#2563EB"/>'
    '<path d="M20 30.5C17.5 27 17.5 24.2 20 23.2C22.5 24.2 22.5 27 20 30.5Z" fill="#2563EB"/>'
    '<path d="M9.5 20C13 17.5 15.8 17.5 16.8 20C15.8 22.5 13 22.5 9.5 20Z" fill="#60A5FA"/>'
    '</svg>'
)


def render_html(html: str) -> None:
    """Render HTML safely in Streamlit without CommonMark 4-space indentation code-block issues."""
    compact = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def inject_global_css() -> None:
    """Apply clean White + Blue theme CSS without breaking Streamlit controls."""
    render_html(
        f"""
        <style>
        /* Main Canvas & Typography */
        .stApp {{
            background-color: {PALETTE['bg_main']};
            color: {PALETTE['text_primary']};
            font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        .stMainBlockContainer, .block-container {{
            padding-top: 3.2rem;
            padding-bottom: 2.2rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 100% !important;
        }}
        h1, h2, h3, h4 {{
            color: {PALETTE['dark_navy']};
            letter-spacing: -0.015em;
        }}
        p, li, span, label {{
            color: {PALETTE['text_primary']};
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {PALETTE['bg_card']};
            border-right: 1px solid {PALETTE['border']};
        }}
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {{
            color: {PALETTE['dark_navy']};
            font-size: 0.95rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        /* Sidebar Radio Highlight */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            padding: 0.42rem 0.65rem;
            border-radius: 8px;
            margin-bottom: 0.15rem;
            border: 1px solid transparent;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background-color: {PALETTE['bg_main']};
            border-color: {PALETTE['border']};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background-color: {PALETTE['light_blue']};
            border-color: {PALETTE['secondary_blue']};
            font-weight: 600;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {{
            color: {PALETTE['primary_blue']};
            font-weight: 600;
        }}

        /* Metric Cards */
        [data-testid="stMetric"] {{
            background-color: {PALETTE['bg_card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            box-shadow: 0 2px 8px rgba(20, 43, 74, 0.04);
            transition: border-color 0.15s ease, box-shadow 0.15s ease;
        }}
        [data-testid="stMetric"]:hover {{
            border-color: {PALETTE['secondary_blue']};
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.08);
        }}
        [data-testid="stMetricLabel"] p {{
            color: {PALETTE['text_secondary']};
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            white-space: normal;
            line-height: 1.25;
        }}
        [data-testid="stMetricValue"] {{
            color: {PALETTE['dark_navy']};
            font-size: 1.48rem;
            font-weight: 700;
            white-space: nowrap;
        }}
        [data-testid="stMetricValue"] > div {{
            overflow: visible;
            text-overflow: clip;
        }}

        /* Custom Cards */
        .aero-card {{
            background-color: {PALETTE['bg_card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 12px;
            padding: 1.15rem 1.3rem;
            box-shadow: 0 2px 8px rgba(20, 43, 74, 0.04);
            margin-bottom: 0.9rem;
        }}
        .aero-header {{
            background-color: {PALETTE['bg_card']};
            border: 1px solid {PALETTE['border']};
            border-top: 3px solid {PALETTE['primary_blue']};
            border-radius: 12px;
            padding: 0.95rem 1.3rem;
            margin-bottom: 1.1rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.85rem;
            box-shadow: 0 2px 10px rgba(20, 43, 74, 0.04);
        }}
        .aero-brand {{
            display: flex;
            align-items: center;
            gap: 0.85rem;
        }}
        .aero-title {{
            font-size: 1.18rem;
            font-weight: 800;
            color: {PALETTE['dark_navy']};
            margin: 0;
            letter-spacing: 0.01em;
        }}
        .aero-subtitle {{
            font-size: 0.84rem;
            color: {PALETTE['text_secondary']};
            margin: 0.1rem 0 0 0;
        }}
        .aero-pills {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            align-items: center;
        }}
        .aero-pill {{
            background-color: {PALETTE['light_blue']};
            color: {PALETTE['primary_blue']};
            border: 1px solid {PALETTE['border']};
            border-radius: 999px;
            padding: 0.25rem 0.7rem;
            font-size: 0.76rem;
            font-weight: 600;
        }}
        .aero-pill-ok {{
            background-color: {PALETTE['healthy_bg']};
            color: {PALETTE['healthy']};
            border: 1px solid #BBF7D0;
            border-radius: 999px;
            padding: 0.25rem 0.7rem;
            font-size: 0.76rem;
            font-weight: 600;
        }}
        .section-title {{
            font-size: 1.25rem;
            font-weight: 700;
            color: {PALETTE['dark_navy']};
            border-bottom: 2px solid {PALETTE['light_blue']};
            padding-bottom: 0.4rem;
            margin-bottom: 0.9rem;
        }}

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.4rem;
            background-color: {PALETTE['bg_card']};
            padding: 0.35rem;
            border-radius: 10px;
            border: 1px solid {PALETTE['border']};
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px;
            color: {PALETTE['text_secondary']};
            font-weight: 600;
            padding: 0.45rem 0.9rem;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: {PALETTE['light_blue']};
            color: {PALETTE['primary_blue']};
        }}

        /* Dataframes & Inputs */
        [data-testid="stDataFrame"] {{
            background-color: {PALETTE['bg_card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 10px;
            overflow: hidden;
        }}
        .stSelectbox > div > div, .stRadio > div {{
            color: {PALETTE['text_primary']};
        }}
        .stButton > button {{
            background-color: {PALETTE['primary_blue']};
            color: #FFFFFF;
            border: none;
            border-radius: 8px;
            font-weight: 600;
        }}
        .stButton > button:hover {{
            background-color: {PALETTE['dark_navy']};
            color: #FFFFFF;
        }}
        </style>
        """
    )


def render_top_header(
    train_engines: int,
    test_engines: int,
    reg_model_count: int,
    clf_model_count: int,
) -> None:
    """Render compact, aviation-inspired top header."""
    render_html(
        f"""
        <div class="aero-header">
            <div class="aero-brand">
                {AVIATION_LOGO_SVG}
                <div>
                    <div class="aero-title">TURBOFAN ENGINE HEALTH INTELLIGENCE SYSTEM</div>
                    <div class="aero-subtitle">Explainable AI-Powered Predictive Maintenance | NASA C-MAPSS FD002</div>
                </div>
            </div>
            <div class="aero-pills">
                <span class="aero-pill">Dataset: NASA C-MAPSS FD002 ({train_engines} Train / {test_engines} Test)</span>
                <span class="aero-pill">6 Operating Regimes</span>
                <span class="aero-pill-ok">Models Ready ({reg_model_count} Reg / {clf_model_count} Clf)</span>
            </div>
        </div>
        """
    )


def render_section_heading(title: str, caption: str | None = None) -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if caption:
        st.caption(caption)


def apply_plotly_theme(fig: go.Figure, height: int | None = None) -> go.Figure:
    """Apply consistent White + Blue Plotly styling across all dashboard charts."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=PALETTE["bg_card"],
        plot_bgcolor=PALETTE["bg_card"],
        font=dict(family="Inter, Segoe UI, sans-serif", color=PALETTE["text_primary"], size=12),
        title_font=dict(color=PALETTE["dark_navy"], size=15),
        xaxis=dict(gridcolor="#EEF3F9", linecolor=PALETTE["border"], zerolinecolor=PALETTE["border"]),
        yaxis=dict(gridcolor="#EEF3F9", linecolor=PALETTE["border"], zerolinecolor=PALETTE["border"]),
        legend=dict(bgcolor="rgba(255,255,255,0.9)", bordercolor=PALETTE["border"], borderwidth=1),
        margin=dict(l=45, r=25, t=50, b=45),
    )
    if height is not None:
        fig.update_layout(height=height)
    return fig
