from __future__ import annotations

import streamlit as st


def inject_styles():
    st.markdown(
        """
        <style>
        html, body, [class*="css"], .stApp {
            font-family: Arial, Helvetica, sans-serif;
        }
        h1, h2, h3, h4, h5, h6,
        [data-testid="stHeading"] * {
            font-family: Georgia, "Times New Roman", Times, serif;
            font-weight: 700;
        }
        .stApp { background: #f7f8fb; color: #1d2433; }
        section[data-testid="stSidebar"] { background: #111827; color: #f9fafb; }
        section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] span { color: #f9fafb; }
        .metric-panel {
            border: 1px solid #d8dee9;
            border-radius: 8px;
            background: #ffffff;
            padding: 16px;
            min-height: 108px;
        }
        .metric-label { font-size: 0.82rem; color: #5b6475; margin-bottom: 4px; }
        .metric-value { font-size: 1.75rem; font-weight: 700; line-height: 1.1; }
        .word-box {
            border: 1px solid #cbd5e1;
            border-radius: 8px;
            background: #ffffff;
            padding: 14px 16px;
            min-height: 92px;
            font-size: 1.5rem;
            font-weight: 650;
            overflow-wrap: anywhere;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def layout_sidebar(available_models):
    st.sidebar.title("ASL Controls")
    conf_thresh = st.sidebar.slider("Confidence threshold", 0.50, 0.99, 0.80, 0.01)
    smoothing = st.sidebar.slider("Smoothing frames", 1, 20, 7)

    options = available_models or ["nn", "rf"]
    default_index = options.index("nn") if "nn" in options else 0
    model_choice = st.sidebar.selectbox("Model", options, index=default_index)

    st.sidebar.markdown("### Word builder")
    st.sidebar.caption("Use the buttons in the dashboard to add, delete, clear, and speak text.")
    return conf_thresh, model_choice, smoothing


def metric_panel(label, value):
    st.markdown(
        f"""
        <div class="metric-panel">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def word_panel(text):
    st.markdown(f'<div class="word-box">{text or "&nbsp;"}</div>', unsafe_allow_html=True)
