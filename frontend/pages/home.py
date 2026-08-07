"""
pages/home.py
-------------
Redesigned home page for Enterprise Credit Risk Assessment Platform.
Provides a clean, professional, executive-friendly landing interface with KPI summaries,
platform feature links, process workflow steps, and core business benefits.
"""

import streamlit as st
from frontend.utils.ui_helpers import render_kpi_card

def render_overview_card(title: str, desc: str, icon_svg: str) -> str:
    """
    Generate HTML string for Platform Overview standard size cards.
    """
    return f"""
    <div class="overview-card">
        <div class="overview-card-title">
            {icon_svg}
            <span>{title}</span>
        </div>
        <p class="overview-card-desc">{desc}</p>
    </div>
    """

def render_benefit_card(title: str, desc: str, icon_svg: str) -> str:
    """
    Generate HTML string for Business Benefits custom centered cards.
    """
    return f"""
    <div class="benefit-card">
        <div class="benefit-card-title">
            {icon_svg}
            <span>{title}</span>
        </div>
        <p class="benefit-card-desc">{desc}</p>
    </div>
    """

# Inline premium SVGs for crisp presentation
icon_assessment = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#3B82F6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"></line><line x1="12" y1="20" x2="12" y2="4"></line><line x1="6" y1="20" x2="6" y2="14"></line></svg>'
icon_performance = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#22C55E" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"></path><path d="M18.7 8l-5.1 5.2-2.8-2.7L7 14.3"></path></svg>'
icon_explainability = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#8B5CF6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="11" y1="8" x2="11" y2="14"></line><line x1="8" y1="11" x2="14" y2="11"></svg>'
icon_project = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#F59E0B" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="16" x2="12" y2="12"></line><line x1="12" y1="8" x2="12.01" y2="8"></svg>'

icon_lock_open = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#22C55E" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"></rect><path d="M7 11V7a5 5 0 0 1 9.9-1"></path></svg>'
icon_speed = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#3B82F6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><polyline points="12 6 12 12 16 14"></polyline></svg>'
icon_gavel = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#F59E0B" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14.5 17.5L3 6v5h5l11.5-11.5"></path><path d="M13 19h8"></path><path d="M16 16l4 4"></path><path d="M19 21h2"></path></svg>'

def render_home_page() -> None:
    """
    Render the Home page.
    """
    st.markdown('<div class="fade-in-section">', unsafe_allow_html=True)


    # -- Hero Section --
    st.markdown(
        """
        <div style="background-color: #1E293B; border: 1px solid #334155; border-radius: 12px; padding: 24px; margin-bottom: 24px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.15);">
            <div style="font-size: 1.5rem; font-weight: 800; color: #F8FAFC; margin-bottom: 8px; letter-spacing: -0.02em;">Enterprise Explainable AI for Credit Underwriting</div>
            <p style="font-size: 0.95rem; color: #94A3B8; line-height: 1.6; margin: 0;">
                Predict borrower credit risk using machine learning while providing transparent SHAP-based explanations for every decision.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # -- KPI Cards (Four Cards) --
    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
    with col_kpi1:
        st.markdown(render_kpi_card("Dataset Size", "1,000 Cases", "#3B82F6"), unsafe_allow_html=True)
    with col_kpi2:
        st.markdown(render_kpi_card("ROC-AUC", "78.4%", "#22C55E"), unsafe_allow_html=True)
    with col_kpi3:
        st.markdown(render_kpi_card("Current Model", "XGBoost Classifier", "#F59E0B"), unsafe_allow_html=True)
    with col_kpi4:
        st.markdown(render_kpi_card("Explainability Engine", "TreeSHAP", "#8B5CF6"), unsafe_allow_html=True)

    st.write("")
    st.write("")

    # -- Platform Overview (Four Equal Cards) --
    st.markdown("### Platform Overview")
    col_feat1, col_feat2, col_feat3, col_feat4 = st.columns(4)
    
    with col_feat1:
        st.markdown(render_overview_card("Credit Assessment", "Evaluate borrower profiles and run real-time risk classification predictions.", icon_assessment), unsafe_allow_html=True)

    with col_feat2:
        st.markdown(render_overview_card("Model Performance", "Track ROC-AUC metrics, confusion matrices, and model classification reports.", icon_performance), unsafe_allow_html=True)

    with col_feat3:
        st.markdown(render_overview_card("Explainability", "Analyze global feature importances and individual SHAP value attributions.", icon_explainability), unsafe_allow_html=True)

    with col_feat4:
        st.markdown(render_overview_card("Project Overview", "Explore the platform architecture, literature gaps, and research motivations.", icon_project), unsafe_allow_html=True)

    st.write("")
    st.write("")

    # -- Workflow (Visual Connected Numbered Flow) --
    st.markdown("### Underwriting & Decision Flow")
    
    col_w1, col_arr1, col_w2, col_arr2, col_w3, col_arr3, col_w4, col_arr4, col_w5, col_arr5, col_w6 = st.columns(
        [1.6, 0.2, 1.8, 0.2, 1.8, 0.2, 1.8, 0.2, 1.8, 0.2, 1.8]
    )

    with col_w1:
        st.markdown(
            """
            <div style="background-color: #1E293B; border: 1px solid #334155; border-top: 3px solid #3B82F6; border-radius: 8px; text-align: center; padding: 14px 8px; min-height: 100px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);">
                <div style="font-size: 0.85rem; font-weight: 700; color: #F8FAFC; margin-bottom: 4px;">1. Applicant</div>
                <div style="font-size: 11px; color: #94A3B8; line-height: 1.3;">Collect financial inputs</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_arr1:
        st.markdown('<div style="text-align: center; padding-top: 36px; color: #3B82F6; font-size: 18px; font-weight: bold;"> -> </div>', unsafe_allow_html=True)

    with col_w2:
        st.markdown(
            """
            <div style="background-color: #1E293B; border: 1px solid #334155; border-top: 3px solid #3B82F6; border-radius: 8px; text-align: center; padding: 14px 8px; min-height: 100px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);">
                <div style="font-size: 0.85rem; font-weight: 700; color: #F8FAFC; margin-bottom: 4px;">2. Feature Engine</div>
                <div style="font-size: 11px; color: #94A3B8; line-height: 1.3;">Calculate liquidity ratios</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_arr2:
        st.markdown('<div style="text-align: center; padding-top: 36px; color: #3B82F6; font-size: 18px; font-weight: bold;"> -> </div>', unsafe_allow_html=True)

    with col_w3:
        st.markdown(
            """
            <div style="background-color: #1E293B; border: 1px solid #334155; border-top: 3px solid #3B82F6; border-radius: 8px; text-align: center; padding: 14px 8px; min-height: 100px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);">
                <div style="font-size: 0.85rem; font-weight: 700; color: #F8FAFC; margin-bottom: 4px;">3. Prediction Model</div>
                <div style="font-size: 11px; color: #94A3B8; line-height: 1.3;">Run XGBoost classifier</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_arr3:
        st.markdown('<div style="text-align: center; padding-top: 36px; color: #3B82F6; font-size: 18px; font-weight: bold;"> -> </div>', unsafe_allow_html=True)

    with col_w4:
        st.markdown(
            """
            <div style="background-color: #1E293B; border: 1px solid #334155; border-top: 3px solid #3B82F6; border-radius: 8px; text-align: center; padding: 14px 8px; min-height: 100px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);">
                <div style="font-size: 0.85rem; font-weight: 700; color: #F8FAFC; margin-bottom: 4px;">4. Classification</div>
                <div style="font-size: 11px; color: #94A3B8; line-height: 1.3;">Assign credit rating labels</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_arr4:
        st.markdown('<div style="text-align: center; padding-top: 36px; color: #3B82F6; font-size: 18px; font-weight: bold;"> -> </div>', unsafe_allow_html=True)

    with col_w5:
        st.markdown(
            """
            <div style="background-color: #1E293B; border: 1px solid #334155; border-top: 3px solid #3B82F6; border-radius: 8px; text-align: center; padding: 14px 8px; min-height: 100px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);">
                <div style="font-size: 0.85rem; font-weight: 700; color: #F8FAFC; margin-bottom: 4px;">5. SHAP Explanation</div>
                <div style="font-size: 11px; color: #94A3B8; line-height: 1.3;">Attribute feature decisions</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_arr5:
        st.markdown('<div style="text-align: center; padding-top: 36px; color: #3B82F6; font-size: 18px; font-weight: bold;"> -> </div>', unsafe_allow_html=True)

    with col_w6:
        st.markdown(
            """
            <div style="background-color: #1E293B; border: 1px solid #334155; border-top: 3px solid #3B82F6; border-radius: 8px; text-align: center; padding: 14px 8px; min-height: 100px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);">
                <div style="font-size: 0.85rem; font-weight: 700; color: #F8FAFC; margin-bottom: 4px;">6. Recommendations</div>
                <div style="font-size: 11px; color: #94A3B8; line-height: 1.3;">Restructure risky parameters</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")
    st.write("")

    # -- Business Benefits (Three Cards) --
    st.markdown("### Business Benefits")
    col_ben1, col_ben2, col_ben3 = st.columns(3)

    with col_ben1:
        st.markdown(render_benefit_card("Transparent Decisions", "Understand exactly which features drive risk assignments for auditable policies.", icon_lock_open), unsafe_allow_html=True)

    with col_ben2:
        st.markdown(render_benefit_card("Faster Credit Assessment", "Process credit applications in milliseconds while preserving rigorous validation checks.", icon_speed), unsafe_allow_html=True)

    with col_ben3:
        st.markdown(render_benefit_card("Regulatory Compliance", "Adhere to credit disclosure acts by providing automated explainable explanations.", icon_gavel), unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)
