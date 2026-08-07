"""
pages/performance.py
--------------------
Model Performance Page.
Displays high-fidelity Plotly interactive charts for Confusion Matrix and ROC Curve.
Includes premium HTML metric cards styled with dark banking aesthetics.
"""

import sys
import json
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.figure_factory as ff
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

# -- Ensure backend/ and frontend/ are in sys.path ----------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
BACKEND_DIR = ROOT_DIR / "backend"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

try:
    from utils.config import CLASSIFICATION_REPORT_PATH
    from frontend.utils.data_loader import load_cached_pipeline_data
    from frontend.utils.ui_helpers import render_kpi_card
except ImportError as e:
    st.error(f"Unable to load performance page dependencies. Please contact your system administrator.")

def parse_classification_report(text: str) -> pd.DataFrame:
    """
    Parse the standard text classification report into a clean table structure.
    """
    rows = []
    lines = text.split("\n")
    for line in lines:
        line = line.strip()
        if not line or line.startswith("Classification") or line.startswith("===") or line.startswith("precision"):
            continue
        parts = line.split()
        if not parts:
            continue
        
        # Parse accuracy row
        if parts[0] == "accuracy":
            val = parts[1]
            sup = parts[2]
            rows.append({
                "Class / Metric": "Accuracy",
                "Precision": "-",
                "Recall": "-",
                "F1-Score": val,
                "Support": sup
            })
        elif parts[0] == "macro" and parts[1] == "avg":
            rows.append({
                "Class / Metric": "Macro Average",
                "Precision": parts[2],
                "Recall": parts[3],
                "F1-Score": parts[4],
                "Support": parts[5]
            })
        elif parts[0] == "weighted" and parts[1] == "avg":
            rows.append({
                "Class / Metric": "Weighted Average",
                "Precision": parts[2],
                "Recall": parts[3],
                "F1-Score": parts[4],
                "Support": parts[5]
            })
        elif parts[0] == "Low" and parts[1] == "Risk":
            rows.append({
                "Class / Metric": "Low Risk (Class 0)",
                "Precision": parts[3],
                "Recall": parts[4],
                "F1-Score": parts[5],
                "Support": parts[6]
            })
        elif parts[0] == "High" and parts[1] == "Risk":
            rows.append({
                "Class / Metric": "High Risk (Class 1)",
                "Precision": parts[3],
                "Recall": parts[4],
                "F1-Score": parts[5],
                "Support": parts[6]
            })
            
    df = pd.DataFrame(rows)
    return df

def render_performance_page() -> None:
    """
    Render the Model Performance page.
    """
    st.markdown('<div class="fade-in-section">', unsafe_allow_html=True)
    

    # Load resources and predictions via cached loader
    try:
        pipeline_data = load_cached_pipeline_data()
        y_test = pipeline_data["y_test"]
        y_pred = pipeline_data["y_pred"]
        y_proba = pipeline_data["y_proba"]
        model_name = "XGBoost Classifier"
    except Exception as e:
        st.error("Model performance data could not be loaded. Please ensure the training pipeline has been executed.")
        return

    # Calculate metrics
    accuracy = (y_pred == y_test).mean()
    from sklearn.metrics import precision_score, recall_score, f1_score
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    auc_score = roc_auc_score(y_test, y_proba)

    # -- 1. KPI Cards (Using shared premium HTML cards with tooltips) ----------
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown(render_kpi_card(
            "Accuracy", f"{accuracy*100:.2f}%", "#3B82F6",
            tooltip="Accuracy: The percentage of correctly classified borrowers out of all assessments."
        ), unsafe_allow_html=True)

    with col2:
        st.markdown(render_kpi_card(
            "Precision", f"{precision*100:.2f}%", "#F59E0B",
            tooltip="Precision: Of all applicants flagged as high risk, the percentage that were genuinely high risk. High precision minimizes false rejections."
        ), unsafe_allow_html=True)

    with col3:
        st.markdown(render_kpi_card(
            "Recall", f"{recall*100:.2f}%", "#22C55E",
            tooltip="Recall (Sensitivity): Of all genuinely high-risk applicants, the percentage correctly identified. High recall minimizes missed defaults."
        ), unsafe_allow_html=True)

    with col4:
        st.markdown(render_kpi_card(
            "F1-Score", f"{f1*100:.2f}%", "#EF4444",
            tooltip="F1-Score: The harmonic mean of Precision and Recall. A balanced metric especially useful when classes are imbalanced."
        ), unsafe_allow_html=True)

    with col5:
        st.markdown(render_kpi_card(
            "ROC-AUC", f"{auc_score*100:.2f}%", "#8B5CF6",
            tooltip="ROC-AUC: Area Under the ROC Curve. Measures the model's ability to discriminate between low-risk and high-risk borrowers across all thresholds. Higher is better."
        ), unsafe_allow_html=True)

    # Spacing
    st.write("")
    st.write("")

    # -- 2. Plotly Visualizations (Side-by-Side Containers) ------------------
    st.markdown("### Model Evaluations")
    col_plots1, col_plots2 = st.columns(2)

    with col_plots1:
        with st.container(border=True):
            st.markdown("### Confusion Matrix")
            
            # Compute raw confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            x_labels = ["Low Risk (0)", "High Risk (1)"]
            y_labels = ["Low Risk (0)", "High Risk (1)"]
            z_text = [[str(val) for val in row] for row in cm]

            # Generate Plotly Annotated Heatmap
            fig_cm = ff.create_annotated_heatmap(
                z=cm,
                x=x_labels,
                y=y_labels,
                annotation_text=z_text,
                colorscale=[[0, '#1E293B'], [1, '#3B82F6']],  # Premium deep blue scale
                showscale=False
            )

            fig_cm.update_layout(
                xaxis=dict(title='Predicted Label', color='#94A3B8', side='bottom'),
                yaxis=dict(title='True Label', color='#94A3B8', autorange='reversed'),
                paper_bgcolor='#1E293B',
                plot_bgcolor='#1E293B',
                margin=dict(l=60, r=40, t=40, b=60),
                height=380,
            )

            # Format cell font styles
            for i in range(len(fig_cm.layout.annotations)):
                fig_cm.layout.annotations[i].font.size = 14
                fig_cm.layout.annotations[i].font.color = '#F8FAFC'
                fig_cm.layout.annotations[i].font.weight = 'bold'

            st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})

    with col_plots2:
        with st.container(border=True):
            st.markdown("### ROC Curve")

            fpr, tpr, _ = roc_curve(y_test, y_proba)
            
            # Generate Plotly Line Plot
            fig_roc = go.Figure()

            # ROC curve line
            fig_roc.add_trace(go.Scatter(
                x=fpr, 
                y=tpr,
                mode='lines',
                line=dict(color='#3B82F6', width=3),
                name=f'{model_name} (AUC = {auc_score:.4f})',
                hovertemplate='FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>'
            ))

            # Baseline random classifier line
            fig_roc.add_trace(go.Scatter(
                x=[0, 1], 
                y=[0, 1],
                mode='lines',
                line=dict(color='#EF4444', width=1.5, dash='dash'),
                name='Random Classifier',
                hoverinfo='none'
            ))

            fig_roc.update_layout(
                xaxis=dict(
                    title='False Positive Rate',
                    color='#94A3B8',
                    gridcolor='rgba(255, 255, 255, 0.08)',
                    zerolinecolor='rgba(255, 255, 255, 0.08)',
                    range=[0, 1]
                ),
                yaxis=dict(
                    title='True Positive Rate',
                    color='#94A3B8',
                    gridcolor='rgba(255, 255, 255, 0.08)',
                    zerolinecolor='rgba(255, 255, 255, 0.08)',
                    range=[0, 1.05]
                ),
                paper_bgcolor='#1E293B',
                plot_bgcolor='#1E293B',
                legend=dict(
                    font=dict(color='#94A3B8', size=11),
                    bgcolor='rgba(0, 0, 0, 0)',
                    yanchor='bottom',
                    y=0.05,
                    xanchor='right',
                    x=0.95
                ),
                margin=dict(l=40, r=40, t=20, b=40),
                height=380,
                hovermode='x'
            )

            st.plotly_chart(fig_roc, use_container_width=True, config={"displayModeBar": False})
            st.markdown("<p style='font-size: 0.8rem; color: #94A3B8; text-align: center; margin-top: -10px;'>Higher ROC-AUC indicates better class discrimination.</p>", unsafe_allow_html=True)

    # -- 3. Classification Report as a professional table --------------------
    st.markdown("### Classification Precision Breakdown")
    with st.container(border=True):
        try:
            with open(CLASSIFICATION_REPORT_PATH, "r", encoding="utf-8") as f:
                report_text = f.read()
            report_df = parse_classification_report(report_text)
            
            # Display formatted table
            st.dataframe(
                report_df,
                hide_index=True,
                use_container_width=True
            )
        except Exception as e:
            st.info("No classification report data available.")

    st.markdown('</div>', unsafe_allow_html=True)
