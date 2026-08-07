"""
pages/explainability.py
-----------------------
Explainability Page.
Displays interactive Plotly Horizontal Bar chart for Feature Importance
alongside pre-generated high-resolution static SHAP summary beeswarm
and local waterfall attributions inside native dark cards.
"""

import sys
from pathlib import Path
import streamlit as st
import plotly.express as px

# -- Ensure backend/ and frontend/ are in sys.path ----------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
BACKEND_DIR = ROOT_DIR / "backend"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

try:
    from utils.config import (
        SHAP_SUMMARY_PATH,
        SHAP_WATERFALL_PATH
    )
    from frontend.utils.data_loader import load_cached_pipeline_data
    from frontend.utils.ui_helpers import render_kpi_card
except ImportError as e:
    st.error("Unable to load explainability page dependencies. Please contact your system administrator.")

def render_explainability_page() -> None:
    """
    Render the Explainability page.
    """
    st.markdown('<div class="fade-in-section">', unsafe_allow_html=True)
    

    # Load cached SHAP data for Plotly horizontal bar chart
    try:
        pipeline_data = load_cached_pipeline_data()
        importance_df = pipeline_data["importance_df"]
        y_pred = pipeline_data["y_pred"]
        y_proba = pipeline_data["y_proba"]
    except Exception as e:
        st.error("Explainability data could not be loaded. Please ensure the training pipeline has been executed.")
        return

    # -- Global SHAP Plots (Two-Column Layout) ----------------------------------
    st.markdown("### Global Explanation")
    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("### Global SHAP Summary")
            if SHAP_SUMMARY_PATH.exists():
                st.image(str(SHAP_SUMMARY_PATH), width="stretch")
                st.caption("SHAP beeswarm summary plot showing the distribution of feature impacts across the population.")
            else:
                st.info("No data available")

    with col2:
        with st.container(border=True):
            st.markdown("### Feature Importance")
            
            # Render interactive Plotly Horizontal Bar Plot
            fig_bar = px.bar(
                importance_df,
                x='Importance',
                y='Feature',
                orientation='h',
                color='Importance',
                color_continuous_scale=[[0, '#1E3A8A'], [1, '#3B82F6']],  # Premium blue gradient
                labels={'Importance': 'Mean |SHAP Value|', 'Feature': 'Feature Name'}
            )
            
            fig_bar.update_coloraxes(showscale=False)  # Hide raw scale to look clean

            fig_bar.update_layout(
                xaxis=dict(
                    title='Mean |SHAP Value| (Impact Magnitude)',
                    color='#94A3B8',
                    gridcolor='rgba(255, 255, 255, 0.08)',
                    zerolinecolor='rgba(255, 255, 255, 0.08)'
                ),
                yaxis=dict(
                    title='',
                    color='#F8FAFC',  # Keep y-labels (feature names) bright white
                ),
                paper_bgcolor='#1E293B',
                plot_bgcolor='#1E293B',
                margin=dict(l=10, r=10, t=10, b=40),
                height=380,
                hovermode='y unified'
            )

            st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})
            st.caption("Feature importances ranked by mean absolute SHAP value impact on classifications.")

    # -- Local Waterfall (Instance-Level) --
    st.markdown("### Prediction Explanation")
    
    # Calculate sample 0 metadata to display above chart
    pred_0 = y_pred[0]
    proba_0 = y_proba[0]
    risk_label_0 = "High Risk" if pred_0 == 1 else "Low Risk"
    risk_color_0 = "#EF4444" if pred_0 == 1 else "#22C55E"

    with st.container(border=True):
        st.markdown("### Local Explanation")
        
        # Display Predicted Risk and Probability above chart
        col_meta1, col_meta2 = st.columns(2)
        with col_meta1:
            st.markdown(render_kpi_card("Predicted Risk", risk_label_0, risk_color_0), unsafe_allow_html=True)
        with col_meta2:
            st.markdown(render_kpi_card("Probability", f"{proba_0 * 100:.1f}%", risk_color_0), unsafe_allow_html=True)
            
        if SHAP_WATERFALL_PATH.exists():
            st.image(str(SHAP_WATERFALL_PATH), width="stretch")
            st.caption("Waterfall plot showing how individual feature attributions push the model output from base expectation to prediction score.")
        else:
            st.info("No data available")

    st.markdown('</div>', unsafe_allow_html=True)
