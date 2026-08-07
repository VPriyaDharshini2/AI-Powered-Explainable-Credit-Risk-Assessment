"""
app.py
------
Main entry point for the redesigned Credit Risk Dashboard.
Defines page layout configurations, manages sidebar navigation, and routes to modular page renderers.
"""

import os
import sys
from pathlib import Path
import streamlit as st

# -- Configure Streamlit Page Layout ------------------------------------------
st.set_page_config(
    page_title="Enterprise Credit Risk Assessment Platform",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -- Ensure backend/ is in python path ------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Ensure root directory is in path to resolve frontend package
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Import utilities
try:
    from frontend.utils.styles import inject_banking_css
    inject_banking_css()
except ImportError as e:
    st.error(f"Failed to load styling utilities: {e}")

# Import pages
try:
    from frontend.pages.home import render_home_page
    from frontend.pages.predict import render_predict_page
    from frontend.pages.performance import render_performance_page
    from frontend.pages.explainability import render_explainability_page
    from frontend.pages.about import render_about_page
except ImportError as e:
    st.error(f"Failed to import application pages: {e}")

# -- Sidebar Branding --------------------------------------------------------
st.sidebar.markdown(
    """
    <div style="padding: 0px 0 2px 0;">
        <div style="font-size: 15px; font-weight: 800; color: #F8FAFC; letter-spacing: -0.02em; line-height: 1.1; margin-bottom: 3px;">Enterprise Credit Risk Assessment Platform</div>
        <div style="font-size: 9px; color: #94A3B8; font-weight: 500; letter-spacing: 0.2px; line-height: 1.2;">Explainable AI Powered Credit Decision Intelligence</div>
    </div>
    <div style="height: 1px; background-color: #334155; margin-top: 8px; margin-bottom: 12px;"></div>
    """,
    unsafe_allow_html=True
)

# -- Sidebar Navigation --------------------------------------------------------
navigation_options = {
    ":material/dashboard: Overview": "Overview",
    ":material/assessment: Credit Assessment": "Credit Assessment",
    ":material/analytics: Performance": "Performance",
    ":material/query_stats: Explainability": "Explainability",
    ":material/info: About": "About"
}

navigation_labels = list(navigation_options.keys())

selected_label = st.sidebar.radio(
    "Navigation Menu",
    options=navigation_labels,
    label_visibility="collapsed"
)

page_selection = navigation_options[selected_label]

# -- Pre-run Validation check --------------------------------------------------
from utils.config import BEST_MODEL_PATH, PREPROCESSOR_PIPELINE_PATH

missing_files = []
if not BEST_MODEL_PATH.exists():
    missing_files.append("best_model.joblib")
if not PREPROCESSOR_PIPELINE_PATH.exists():
    missing_files.append("preprocessor_pipeline.joblib")

if missing_files:
    status_text = "Offline"
    status_color = "#EF4444"
    status_bg = "rgba(239, 68, 68, 0.08)"
    status_border = "#EF4444"
else:
    status_text = "Operational"
    status_color = "#22C55E"
    status_bg = "rgba(34, 197, 94, 0.08)"
    status_border = "#22C55E"

st.sidebar.markdown(
    f"""
    <div style="margin-top: 14px; padding-top: 12px; border-top: 1px solid #334155;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="font-size: 11px; font-weight: 600; color: #94A3B8; letter-spacing: 0.5px;">System Status</span>
            <span style="display: inline-flex; align-items: center; gap: 6px; font-size: 11px; font-weight: 600; color: {status_color}; background-color: {status_bg}; padding: 2px 8px; border-radius: 4px; border: 1px solid {status_color}33;">
                {status_text}
            </span>
        </div>
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <span style="font-size: 11px; font-weight: 600; color: #94A3B8; letter-spacing: 0.5px;">Model Version</span>
            <span style="font-size: 11px; font-weight: 600; color: #F8FAFC; background-color: #1E293B; padding: 2px 8px; border-radius: 4px; border: 1px solid #334155;">
                XGBoost v1.0
            </span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# -- Page Routing --------------------------------------------------------------
if page_selection == "Overview":
    render_home_page()
elif page_selection == "Credit Assessment":
    render_predict_page()
elif page_selection == "Performance":
    render_performance_page()
elif page_selection == "Explainability":
    render_explainability_page()
elif page_selection == "About":
    render_about_page()

# -- Sidebar Footer ------------------------------------------------------------
st.sidebar.markdown(
    """
    <div style="margin-top: 24px; padding-top: 12px; border-top: 1px solid #1E293B; text-align: center;">
        <div style="font-size: 10px; color: #334155; font-weight: 600; letter-spacing: 0.3px; margin-bottom: 4px;">
            Enterprise Credit Risk Assessment Platform
        </div>
        <div style="font-size: 9px; color: #1E293B; letter-spacing: 0.2px; margin-bottom: 6px;">
            Version 1.0 &nbsp;|&nbsp; Industrial Project
        </div>
        <div style="font-size: 9px; color: #334155; letter-spacing: 0.1px; line-height: 1.5;">
            Python &nbsp;|&nbsp; Streamlit &nbsp;|&nbsp; XGBoost<br>
            SHAP &nbsp;|&nbsp; Scikit-Learn &nbsp;|&nbsp; Plotly
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
