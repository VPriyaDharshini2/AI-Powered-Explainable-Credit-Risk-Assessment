"""
pages/predict.py
----------------
Credit Assessment Page.
Renders a 2-column input form, executes backend model inference, and presents results in
high-end KPI cards, custom Plotly visualizations, SHAP waterfall plots, and stylized recommendation alerts.
All visualizations and metrics render inside native containers with unified aesthetics.

Production improvements:
  - Step-by-step loading states with business-language messages
  - Professional empty state before first prediction
  - Clean error handling (no raw tracebacks in UI)
  - Export: prediction CSV + SHAP waterfall PNG download buttons
  - Enhanced recommendation cards (severity, why, mitigation)
  - Shared KPI card from ui_helpers
"""

import io
import sys
import time
import logging
import datetime
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -- Configure module-level logger (technical errors hidden from UI) ------------
logger = logging.getLogger(__name__)

# Set Matplotlib dark theme params to blend with st UI
plt.rcParams.update(
    {
        "figure.facecolor": "#1E293B",
        "axes.facecolor": "#1E293B",
        "axes.edgecolor": (1.0, 1.0, 1.0, 0.15),
        "axes.labelcolor": "#F8FAFC",
        "xtick.color": "#94A3B8",
        "ytick.color": "#94A3B8",
        "text.color": "#F8FAFC",
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "#1E293B",
    }
)

# -- Ensure backend/ and frontend/ are in sys.path ----------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
BACKEND_DIR = ROOT_DIR / "backend"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

try:
    from preprocessing.preprocessor import encode_binary_sex
    from feature_engineering.feature_engineer import apply_all_features
    from utils.config import (
        BEST_MODEL_PATH,
        PREPROCESSOR_PIPELINE_PATH,
        SHAP_EXPLAINER_PATH,
        FEATURE_NAMES_PATH
    )
    from frontend.utils.recommender import generate_recommendations
    from frontend.utils.ui_helpers import render_kpi_card
except ImportError as e:
    logger.error("Failed to import backend modules: %s", e)
    st.error("Application dependencies could not be loaded. Please contact your system administrator.")
    st.stop()


@st.cache_resource
def load_pipeline_resources():
    """
    Load and cache backend model, preprocessor, feature names, and SHAP explainer.
    Cached to prevent repeated disk reads across page interactions.
    """
    import joblib
    model = joblib.load(BEST_MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PIPELINE_PATH)
    explainer = joblib.load(SHAP_EXPLAINER_PATH)
    feature_names = joblib.load(FEATURE_NAMES_PATH)
    return model, preprocessor, explainer, feature_names


def render_recommendation_card(rec: dict) -> str:
    """
    Generate an HTML string for a styled recommendation card.

    Displays title, severity badge, business explanation, why-it-matters,
    and concrete mitigation steps.

    Parameters
    ----------
    rec : dict
        Recommendation dict with keys: title, message, type, severity, why, mitigation.

    Returns
    -------
    str
        HTML string for st.markdown with unsafe_allow_html=True.
    """
    severity = rec.get("severity", "medium")
    rec_type = rec.get("type", "info")

    severity_colors = {
        "critical": "#EF4444",
        "high":     "#F97316",
        "medium":   "#F59E0B",
        "low":      "#22C55E",
    }
    color = severity_colors.get(severity, "#3B82F6")

    title      = rec.get("title", "Recommendation")
    message    = rec.get("message", "")
    why        = rec.get("why", "")
    mitigation = rec.get("mitigation", "")

    why_block = (
        f'<div style="margin-top:8px;font-size:0.82rem;color:#94A3B8;line-height:1.45;">'
        f'<span style="color:#64748B;font-weight:600;">Why it matters: </span>{why}</div>'
    ) if why else ""

    mitigation_block = (
        f'<div style="margin-top:6px;font-size:0.82rem;color:#94A3B8;line-height:1.45;">'
        f'<span style="color:#64748B;font-weight:600;">Suggested action: </span>{mitigation}</div>'
    ) if mitigation else ""

    return f"""
    <div style="background-color:#1E293B;border:1px solid #334155;border-left:5px solid {color};
                border-radius:4px 12px 12px 4px;padding:18px;margin-bottom:14px;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
            <div style="font-weight:700;font-size:0.95rem;color:#F8FAFC;letter-spacing:-0.01em;">{title}</div>
            <div style="font-size:10px;font-weight:600;color:{color};background-color:rgba(255,255,255,0.02);
                        padding:2px 8px;border-radius:12px;border:1px solid {color}33;
                        text-transform:uppercase;letter-spacing:0.05em;">
                {severity.capitalize()} Priority
            </div>
        </div>
        <div style="font-size:0.85rem;color:#94A3B8;line-height:1.45;">{message}</div>
        {why_block}
        {mitigation_block}
    </div>
    """


def get_human_feature_name(name: str) -> str:
    """
    Map raw database feature names to business-friendly lending terminology in Title Case.
    """
    mapping = {
        "savings_checking_score": "Savings and Checking Reserves",
        "Duration": "Loan Repayment Term Duration",
        "loan_duration_ratio": "Loan Duration-to-Amount Ratio",
        "Credit amount": "Requested Credit Amount",
        "Checking account": "Checking Account",
        "Saving accounts": "Savings Account",
        "Age": "Applicant Age",
        "Purpose": "Loan Purpose Category",
        "Housing": "Housing Tenure Type",
        "Employment": "Employment Tenure Length",
        "employment_stability": "Employment Stability",
        "housing_risk_score": "Housing Risk Score",
        "age_group": "Age Category",
    }
    return mapping.get(name, name)


def render_decision_summary_section(
    risk_level: str,
    y_prob: float,
    confidence: float,
    contributions_df: pd.DataFrame,
    recs: list
) -> None:
    """
    Render the Decision Summary natively using Streamlit components.
    Provides a human-readable explanation of the model prediction for
    non-technical stakeholders (loan officers, managers, recruiters).
    """
    with st.container(border=True):
        st.markdown("### Decision Summary")
        st.markdown("---")

        # 1. Decision Overview
        st.markdown("**Decision Overview**")
        st.markdown(
            f"The applicant has been classified as **{risk_level}** with a predicted "
            f"default probability of **{y_prob * 100:.1f}%**."
        )
        st.write("")

        # 2. Primary Decision Drivers
        st.markdown("**Primary Decision Drivers**")
        if not contributions_df.empty:
            top_factors = contributions_df.head(3)
            for _, row in top_factors.iterrows():
                feat_human = get_human_feature_name(row["Feature"])
                effect = "increased" if row["SHAP Value"] > 0 else "reduced"
                st.markdown(f"- **{feat_human}** {effect} the predicted credit risk.")
        else:
            st.markdown("- No significant factors identified.")
        st.write("")

        # 3. Business Interpretation
        st.markdown("**Business Interpretation**")
        if risk_level == "Low Risk":
            interpretation = (
                "The model recommends standard automated processing because the predicted default risk is low "
                "and the borrower profile exhibits stable financial indicators. The primary factors indicate "
                "a high likelihood of regular loan repayment."
            )
        elif risk_level == "Medium Risk":
            interpretation = (
                "The model assigned a Medium Risk classification because both favourable and unfavourable financial "
                "indicators were present. Since the confidence is moderate, manual underwriting review is recommended "
                "before making a final lending decision."
            )
        else:
            interpretation = (
                "The model recommends declining credit approval because the predicted default probability is high "
                "and major risk factors exceed acceptable lending tolerance limits. Critical indicators suggest a high "
                "exposure to credit default risk."
            )
        st.markdown(interpretation)
        st.write("")

        # 4. Recommended Next Steps
        st.markdown("**Recommended Next Steps**")
        if recs:
            for r in recs[:4]:
                st.markdown(f"- {r['message']}")
        else:
            st.markdown("- Review applicant profile manually.")
            st.markdown("- Verify employment stability.")
            st.markdown("- Validate monthly income.")
            st.markdown("- Improve savings reserves before approval.")


def render_empty_state() -> None:
    """
    Render a professional placeholder displayed before any prediction is generated.
    """
    st.markdown(
        """
        <div style="background-color:#1E293B;border:1px solid #334155;border-radius:12px;
                    padding:48px 32px;text-align:center;margin-top:8px;">
            <div style="font-size:1.1rem;font-weight:700;color:#F8FAFC;margin-bottom:10px;">
                No Assessment Generated Yet
            </div>
            <div style="font-size:0.9rem;color:#64748B;line-height:1.6;max-width:480px;margin:0 auto;">
                Complete the borrower profile form above and click
                <strong style="color:#94A3B8;">Predict Credit Risk</strong>
                to generate a real-time credit risk assessment with SHAP explainability and
                risk mitigation recommendations.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def build_export_csv(
    age, sex, job, housing, credit_amount, duration,
    purpose, saving_accounts, checking_account,
    risk_level, y_prob, confidence, recommended_action,
    contributions_df, now_str
) -> bytes:
    """
    Build a well-structured CSV export of the prediction results.
    Returns bytes ready for st.download_button.
    """
    profile_rows = [
        {"Section": "Borrower Profile", "Field": "Age (Years)", "Value": age},
        {"Section": "Borrower Profile", "Field": "Sex", "Value": sex},
        {"Section": "Borrower Profile", "Field": "Job Classification", "Value": job},
        {"Section": "Borrower Profile", "Field": "Housing Type", "Value": housing},
        {"Section": "Loan Details", "Field": "Credit Amount ($)", "Value": credit_amount},
        {"Section": "Loan Details", "Field": "Duration (Months)", "Value": duration},
        {"Section": "Loan Details", "Field": "Purpose", "Value": purpose},
        {"Section": "Loan Details", "Field": "Savings Account", "Value": saving_accounts},
        {"Section": "Loan Details", "Field": "Checking Account", "Value": checking_account},
        {"Section": "Prediction Results", "Field": "Risk Category", "Value": risk_level},
        {"Section": "Prediction Results", "Field": "Default Probability (%)", "Value": f"{y_prob * 100:.1f}"},
        {"Section": "Prediction Results", "Field": "Confidence Score (%)", "Value": f"{confidence * 100:.1f}"},
        {"Section": "Prediction Results", "Field": "Recommended Action", "Value": recommended_action},
        {"Section": "Prediction Results", "Field": "Assessment Timestamp", "Value": now_str},
    ]

    if not contributions_df.empty:
        for _, row in contributions_df.head(5).iterrows():
            profile_rows.append({
                "Section": "SHAP Feature Contributions",
                "Field": get_human_feature_name(row["Feature"]),
                "Value": f"{row['SHAP Value']:.4f} ({row['Impact']})"
            })

    export_df = pd.DataFrame(profile_rows)
    return export_df.to_csv(index=False).encode("utf-8")


def build_export_pdf(
    age, sex, job, housing, credit_amount, duration,
    purpose, saving_accounts, checking_account,
    risk_level, y_prob, confidence, recommended_action,
    contributions_df, recs, waterfall_buf, now_str
) -> bytes:
    """
    Generate an enterprise-grade dark-themed PDF credit assessment report.

    Matches the visual identity of the platform:
    - Background: #0F172A
    - Cards: #1E293B with rounded corners (using custom RoundedTable)
    - Borders: #334155
    - Primary Blue: #3B82F6
    - Success/Low Risk: #22C55E
    - Warning/Medium Risk: #F59E0B
    - Danger/High Risk: #EF4444
    - Text styles and colors perfectly matched

    All layout utilizes ReportLab Platypus flowables  -  no absolute positioning.
    Text auto-wraps and columns align perfectly to prevent clipping.

    Returns
    -------
    bytes
        Raw PDF bytes.
    """
    import io
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        HRFlowable, Image as RLImage, KeepTogether, PageBreak
    )

    # -- Page geometry ----------------------------------------------------------
    PAGE_W, PAGE_H = A4
    MARGIN = 1.7 * cm
    CW = PAGE_W - 2 * MARGIN  # Usable content width (17.6 cm)

    out = io.BytesIO()
    doc = SimpleDocTemplate(
        out,
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="Enterprise Credit Risk Assessment Report",
        author="Enterprise Credit Risk Assessment Platform",
    )

    # -- Colors ----------------------------------------------------------------
    NAVY       = colors.HexColor("#0F172A")  # Background
    CARD       = colors.HexColor("#1E293B")  # Cards
    BORDER     = colors.HexColor("#334155")  # Borders
    BLUE       = colors.HexColor("#3B82F6")  # Primary Blue
    GREEN      = colors.HexColor("#22C55E")  # Success
    AMBER      = colors.HexColor("#F59E0B")  # Warning (Orange)
    RED        = colors.HexColor("#EF4444")  # Danger
    TEXT_LIGHT = colors.HexColor("#F8FAFC")  # Primary Text
    TEXT_MID   = colors.HexColor("#CBD5E1")  # Secondary Text
    TEXT_DIM   = colors.HexColor("#94A3B8")  # Muted Text
    DIV_COLOR  = colors.HexColor("#475569")  # Section Divider
    ROW_A      = colors.HexColor("#162032")  # Alternate row background
    WHITE      = colors.white

    # Risk Accent Color
    if risk_level == "Low Risk":
        RC = GREEN
        RC_HEX = "#22C55E"
    elif risk_level == "Medium Risk":
        RC = AMBER
        RC_HEX = "#F59E0B"
    else:
        RC = RED
        RC_HEX = "#EF4444"

    # Severity Palette for Recommendations
    SEV_MAP = {
        "critical": (RED, "CRITICAL PRIORITY"),
        "high":     (RED, "HIGH PRIORITY"),
        "medium":   (AMBER, "MEDIUM PRIORITY"),
        "low":      (BLUE, "LOW PRIORITY"),
    }

    # -- Custom Flowable: Rounded Table for Cards ------------------------------
    class RoundedTable(Table):
        """A standard Table that draws a rounded background card shape."""
        def __init__(self, data, colWidths=None, rowHeights=None, style=None, repeatRows=0, radius=8, bg_color=None, border_color=None, border_width=1, left_color=None):
            Table.__init__(self, data, colWidths, rowHeights, style, repeatRows)
            self.radius = radius
            self.bg_color = bg_color
            self.border_color = border_color
            self.border_width = border_width
            self.left_color = left_color

        def draw(self):
            self.canv.saveState()
            # Draw card background
            if self.bg_color:
                self.canv.setFillColor(self.bg_color)
            else:
                self.canv.setFillColor(colors.transparent)
            
            # Draw card border
            if self.border_color:
                self.canv.setStrokeColor(self.border_color)
                self.canv.setLineWidth(self.border_width)
            else:
                self.canv.setStrokeColor(colors.transparent)
                self.canv.setLineWidth(0)
            
            self.canv.roundRect(0, 0, self._width, self._height, self.radius, fill=1 if self.bg_color else 0, stroke=1 if self.border_color else 0)
            
            # Left accent highlight bar if specified
            if self.left_color:
                self.canv.setFillColor(self.left_color)
                self.canv.roundRect(0, 0, 6, self._height, self.radius, fill=1, stroke=0)
                self.canv.rect(3, 0, 3, self._height, fill=1, stroke=0)

            self.canv.restoreState()
            Table.draw(self)

    # Helper: Wrap list of elements inside a card
    def make_card(flowable_or_list, border_color=BORDER, bg_color=CARD, radius=8, padding=12, left_color=None):
        if not isinstance(flowable_or_list, list):
            flowable_or_list = [flowable_or_list]
        t = RoundedTable([[flowable_or_list]], colWidths=[CW], radius=radius, bg_color=bg_color, border_color=border_color, left_color=left_color)
        left_pad = padding + 6 if left_color else padding
        t.setStyle(TableStyle([
            ("TOPPADDING", (0, 0), (-1, -1), padding),
            ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
            ("LEFTPADDING", (0, 0), (-1, -1), left_pad),
            ("RIGHTPADDING", (0, 0), (-1, -1), padding),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        return t

    # -- Page background + footer callback (runs on every page) ----------------
    def draw_page_bg(canvas_obj, doc_obj):
        canvas_obj.saveState()
        # Draw background color
        canvas_obj.setFillColor(NAVY)
        canvas_obj.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
        
        # Footer divider line
        canvas_obj.setStrokeColor(BORDER)
        canvas_obj.setLineWidth(0.5)
        canvas_obj.line(MARGIN, 1.25 * cm, PAGE_W - MARGIN, 1.25 * cm)
        
        # Footer text (centered, small muted text)
        canvas_obj.setFont("Helvetica-Bold", 7.5)
        canvas_obj.setFillColor(TEXT_DIM)
        canvas_obj.drawCentredString(
            PAGE_W / 2, 0.85 * cm,
            "Generated using Enterprise Credit Risk Assessment Platform   |   Python  |  Streamlit  |  XGBoost  |  SHAP"
        )
        canvas_obj.setFont("Helvetica", 7)
        canvas_obj.drawCentredString(
            PAGE_W / 2, 0.50 * cm,
            "This report is generated for informational purposes only."
        )
        
        # Page Number (right aligned)
        canvas_obj.drawRightString(PAGE_W - MARGIN, 0.85 * cm, f"Page {doc_obj.page}")
        canvas_obj.restoreState()

    # -- Paragraph Styles ------------------------------------------------------
    styles = getSampleStyleSheet()
    _base = styles["Normal"]

    def PS(name, **kw):
        return ParagraphStyle(name, parent=_base, **kw)

    # Header Card Styles
    PS_TITLE   = PS("pt_title", fontSize=18, fontName="Helvetica-Bold", textColor=TEXT_LIGHT, alignment=TA_CENTER, leading=22)
    PS_SUB     = PS("pt_sub", fontSize=9.5, fontName="Helvetica", textColor=TEXT_DIM, alignment=TA_CENTER, leading=14)
    PS_BADGE   = PS("pt_badge", fontSize=8, fontName="Helvetica-Bold", textColor=BLUE, alignment=TA_CENTER, leading=12)
    PS_TS      = PS("pt_ts", fontSize=7.5, fontName="Helvetica", textColor=TEXT_DIM, alignment=TA_CENTER, leading=11)

    # Section Styles matching website headings
    PS_SECT_TAG   = PS("sec_tag", fontSize=7, fontName="Helvetica-Bold", textColor=BLUE, leading=9, spaceAfter=2)
    PS_SECT_TITLE = PS("sec_title", fontSize=13, fontName="Helvetica-Bold", textColor=TEXT_LIGHT, leading=16, spaceAfter=3)
    PS_SECT_DESC  = PS("sec_desc", fontSize=8.5, fontName="Helvetica", textColor=TEXT_DIM, leading=12, spaceAfter=4)

    # KPI Summary Cards
    PS_KV      = PS("kpi_val", fontSize=13, fontName="Helvetica-Bold", textColor=TEXT_LIGHT, alignment=TA_CENTER, leading=16)
    PS_KL      = PS("kpi_lbl", fontSize=6.5, fontName="Helvetica-Bold", textColor=TEXT_DIM, alignment=TA_CENTER, leading=8)

    # Tables
    PS_TH      = PS("tbl_h", fontSize=8.5, fontName="Helvetica-Bold", textColor=WHITE, leading=12)
    PS_TD_KEY  = PS("tbl_key", fontSize=8.5, fontName="Helvetica-Bold", textColor=TEXT_DIM, leading=12)
    PS_TD_VAL  = PS("tbl_val", fontSize=8.5, fontName="Helvetica", textColor=TEXT_LIGHT, leading=12)
    PS_TD      = PS("tbl_d", fontSize=8.5, fontName="Helvetica", textColor=TEXT_MID, leading=12)

    # Local Explanation
    PS_BODYLG  = PS("body_lg", fontSize=10.5, fontName="Helvetica", textColor=TEXT_LIGHT, leading=16, spaceAfter=4)

    # Recommendations
    PS_RT      = PS("rec_title", fontSize=9.5, fontName="Helvetica-Bold", textColor=TEXT_LIGHT, leading=13)
    PS_RB      = PS("rec_body", fontSize=8.5, fontName="Helvetica", textColor=TEXT_MID, leading=13)
    PS_RS      = PS("rec_sub", fontSize=8, fontName="Helvetica", textColor=TEXT_DIM, leading=12)

    # Caption
    PS_CAP     = PS("cap", fontSize=7.5, fontName="Helvetica", textColor=TEXT_DIM, alignment=TA_CENTER, leading=11)

    # Helper functions for Table items
    def th(t): return Paragraph(str(t), PS_TH)
    def tk(t): return Paragraph(str(t), PS_TD_KEY)
    def tv(t): return Paragraph(str(t), PS_TD_VAL)
    def td(t): return Paragraph(str(t), PS_TD)

    def make_section_header(category_tag, title_text, desc_text):
        elements = []
        elements.append(Paragraph(category_tag.upper(), PS_SECT_TAG))
        elements.append(Paragraph(title_text, PS_SECT_TITLE))
        if desc_text:
            elements.append(Paragraph(desc_text, PS_SECT_DESC))
        elements.append(Spacer(1, 4))
        return elements

    # -- Story Elements --------------------------------------------------------
    story = []

    # 
    # SECTION 1  -  PAGE HEADER CARD
    # 
    hdr_rows = [
        [Paragraph("Enterprise Credit Risk Assessment Platform", PS_TITLE)],
        [Paragraph("Explainable AI Powered Credit Decision Intelligence", PS_SUB)],
        [Paragraph("PREDICTION ASSESSMENT REPORT", PS_BADGE)],
        [Paragraph(f"Generated: {now_str}", PS_TS)],
    ]
    tbl_hdr = Table(hdr_rows, colWidths=[CW])
    tbl_hdr.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0),  (-1, -1), CARD),
        ("BOX",           (0, 0),  (-1, -1), 0.5,  BORDER),
        ("LINEABOVE",     (0, 0),  (-1, 0),  4,    BLUE),
        ("LINEBELOW",     (0, -1), (-1, -1), 2,    BLUE),
        ("TOPPADDING",    (0, 0),  (-1, 0),  20),
        ("TOPPADDING",    (0, 1),  (-1, 2),   4),
        ("TOPPADDING",    (0, 3),  (-1, 3),   6),
        ("BOTTOMPADDING", (0, 0),  (-1, 2),   4),
        ("BOTTOMPADDING", (0, 3),  (-1, 3),  16),
        ("LEFTPADDING",   (0, 0),  (-1, -1), 16),
        ("RIGHTPADDING",  (0, 0),  (-1, -1), 16),
        ("ALIGN",         (0, 0),  (-1, -1), "CENTER"),
        ("VALIGN",        (0, 0),  (-1, -1), "MIDDLE"),
    ]))
    story.append(tbl_hdr)
    story.append(Spacer(1, 0.4 * cm))

    # 
    # SECTION 2  -  PREDICTION SUMMARY (5 Coloured Cards side-by-side)
    # 
    story.extend(make_section_header("Assessment", "Prediction Summary", "Overview of predictions and underwriting output"))

    # Time display formatting
    time_display = now_str[11:19] if len(now_str) >= 19 else now_str

    kpi_items = [
        (risk_level,              "RISK CATEGORY",      RC),
        (f"{y_prob * 100:.1f}%",  "DEFAULT PROBABILITY",RC),
        (f"{confidence * 100:.1f}%", "CONFIDENCE SCORE",BLUE),
        (recommended_action,      "RECOMMENDATION",     RC),
        (time_display,            "ASSESSMENT TIME",    TEXT_DIM),
    ]

    gap = 6
    kpi_w = (CW - 4 * gap) / 5

    kpi_cards = []
    for val, label, color_accent in kpi_items:
        card_content = [
            Paragraph(val, PS_KV),
            Spacer(1, 4),
            Paragraph(label, PS_KL)
        ]
        # Create as a small RoundedTable card
        kpi_card = RoundedTable([[card_content]], colWidths=[kpi_w], radius=6, bg_color=CARD, border_color=color_accent, border_width=1.2)
        kpi_card.setStyle(TableStyle([
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        kpi_cards.append(kpi_card)

    col_widths = []
    row_cells = []
    for idx, card in enumerate(kpi_cards):
        row_cells.append(card)
        col_widths.append(kpi_w)
        if idx < 4:
            row_cells.append(Spacer(1, 1))
            col_widths.append(gap)

    tbl_kpi_row = Table([row_cells], colWidths=col_widths)
    tbl_kpi_row.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(tbl_kpi_row)
    story.append(Spacer(1, 0.45 * cm))

    # 
    # SECTION 3  -  APPLICANT INFORMATION CARD
    # 
    app_headers = make_section_header("Underwriting", "Applicant Information", "Complete profile inputs supplied for scoring model")
    
    JOB_LABELS = {
        0: "Unskilled Non-Resident",
        1: "Unskilled Resident",
        2: "Skilled Employee",
        3: "Highly Skilled / Management",
    }

    # Inner table padding layout
    inner_w = CW - 24
    col_w = inner_w / 4

    app_table_data = [
        [th("Field"), th("Value"), th("Field"), th("Value")],
        [tk("Age"),               tv(f"{age} years"),
         tk("Sex"),               tv(sex.capitalize())],
        [tk("Job Classification"),tv(JOB_LABELS.get(int(job), str(job))),
         tk("Housing Type"),      tv(housing.capitalize())],
        [tk("Credit Amount"),     tv(f"${credit_amount:,}"),
         tk("Duration"),          tv(f"{duration} months")],
        [tk("Savings Account"),   tv(saving_accounts.capitalize()),
         tk("Checking Account"),  tv(checking_account.capitalize())],
        [tk("Loan Purpose"),      tv(purpose.capitalize()),
         tk(""),                  tv("")],
    ]

    tbl_app = Table(app_table_data, colWidths=[col_w * 1.15, col_w * 0.85, col_w * 1.15, col_w * 0.85])
    tbl_app.setStyle(TableStyle([
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [ROW_A, CARD]),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    
    story.append(KeepTogether(app_headers + [make_card(tbl_app, padding=12)]))
    story.append(Spacer(1, 0.45 * cm))

    # 
    # SECTION 4  -  SHAP CONTRIBUTION TABLE CARD
    # 
    shap_headers = make_section_header("Explainability", "SHAP Feature Contributions", "Key drivers influencing risk predictions")

    def impact_para(impact_text):
        hex_c = "#EF4444" if "Increases" in impact_text else "#22C55E"
        return Paragraph(f'<font color="{hex_c}"><b>{impact_text}</b></font>', PS_TD)

    shap_rows = [[th("Feature"), th("SHAP Value"), th("Impact on Risk")]]
    if not contributions_df.empty:
        for _, row in contributions_df.head(7).iterrows():
            shap_rows.append([
                td(get_human_feature_name(row["Feature"])),
                td(f'{row["SHAP Value"]:+.4f}'),
                impact_para(row["Impact"]),
            ])
    else:
        shap_rows.append([td("No SHAP data available"), td(" - "), td(" - ")])

    tbl_shap = Table(shap_rows, colWidths=[inner_w * 0.50, inner_w * 0.22, inner_w * 0.28])
    tbl_shap.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [ROW_A, CARD]),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))

    story.append(KeepTogether(shap_headers + [make_card(tbl_shap, padding=12)]))
    story.append(Spacer(1, 0.45 * cm))

    # 
    # SECTION 5  -  LOCAL EXPLANATION CARD (Highlighted Card)
    # 
    expl_headers = make_section_header("Interpretation", "Local Explanation", "Plain-English explanation of assessment output")

    # Compose explanation sentences
    drv_parts = []
    if not contributions_df.empty:
        for _, row in contributions_df.head(3).iterrows():
            direction = "increased" if row["SHAP Value"] > 0 else "reduced"
            drv_parts.append(f"{get_human_feature_name(row['Feature'])} {direction} the risk")
    drv_text = (", while ".join(drv_parts) + ".") if drv_parts else "No dominant factors identified."

    if risk_level == "Low Risk":
        interp = (
            "The model recommends standard automated processing. The borrower profile "
            "exhibits stable financial indicators and a high likelihood of regular loan repayment."
        )
    elif risk_level == "Medium Risk":
        interp = (
            "The model assigned a Medium Risk classification because both favourable and "
            "unfavourable financial indicators were present. Manual underwriting review is "
            "recommended before making a final lending decision."
        )
    else:
        interp = (
            "The model recommends declining credit approval. The predicted default probability "
            "is high and major risk factors exceed acceptable lending tolerance limits."
        )

    expl_content = [
        Paragraph(
            f'The applicant has been classified as '
            f'<font color="{RC_HEX}"><b>{risk_level}</b></font> '
            f'with a predicted default probability of <b>{y_prob * 100:.1f}%</b>. '
            f'{drv_text}',
            PS_BODYLG
        ),
        Spacer(1, 6),
        Paragraph(interp, PS_BODYLG)
    ]

    story.append(KeepTogether(expl_headers + [make_card(expl_content, border_color=BLUE, padding=14)]))
    story.append(Spacer(1, 0.45 * cm))

    # 
    # SECTION 6  -  RISK MITIGATION RECOMMENDATIONS (Each has own card with accent border)
    # 
    rec_headers = make_section_header("Mitigation", "Risk Mitigation Recommendations", "Actionable advisory policies to lower credit exposure")
    story.extend(rec_headers)

    for idx, r in enumerate(recs):
        sev = r.get("severity", "medium")
        sev_color_obj, sev_label = SEV_MAP.get(sev, (BLUE, "LOW PRIORITY"))

        PS_PRI = PS(f"pri_label_{idx}", fontSize=7.5, fontName="Helvetica-Bold", textColor=sev_color_obj, alignment=TA_RIGHT, leading=10)

        # Build card content row
        rec_rows = [[
            Paragraph(r.get("title", "Advisory Recommendation"), PS_RT),
            Paragraph(sev_label, PS_PRI),
        ]]
        span_cmds = []
        row_i = 1

        fields = [
            (r.get("message"), PS_RB),
            (f'<b>Why it matters:</b> {r["why"]}' if r.get("why") else None, PS_RS),
            (f'<b>Suggested action:</b> {r["mitigation"]}' if r.get("mitigation") else None, PS_RS),
        ]
        for val_text, style_obj in fields:
            if val_text:
                rec_rows.append([Paragraph(val_text, style_obj), ""])
                span_cmds.append(("SPAN", (0, row_i), (1, row_i)))
                row_i += 1

        tbl_rec = Table(rec_rows, colWidths=[CW * 0.76, CW * 0.24])
        tbl_rec.setStyle(TableStyle([
            ("LINEBELOW", (0, 0), (-1, 0), 0.35, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ] + span_cmds))

        # Put recommendation table inside a Rounded Card with a left highlight bar matching severity
        rec_card = make_card(tbl_rec, left_color=sev_color_obj, padding=12)
        story.append(KeepTogether([rec_card, Spacer(1, 0.2 * cm)]))

    story.append(Spacer(1, 0.25 * cm))

    # 
    # SECTION 7  -  SHAP WATERFALL IMAGE CARD (Centered on new page)
    # 
    if waterfall_buf is not None:
        story.append(PageBreak())
        
        waterfall_headers = make_section_header("Visualizations", "SHAP Waterfall Explanation", "Attribution analysis showing feature impacts on scoring")
        story.extend(waterfall_headers)
        
        try:
            waterfall_buf.seek(0)
            img_bytes = waterfall_buf.read()

            # Determine aspect ratio
            try:
                _tmp = RLImage(io.BytesIO(img_bytes))
                orig_w = _tmp.imageWidth
                orig_h = _tmp.imageHeight
                aspect = (orig_h / orig_w) if orig_w > 0 else (2 / 3)
            except Exception:
                aspect = 2 / 3

            target_w = CW * 0.90
            target_h = target_w * aspect

            img = RLImage(io.BytesIO(img_bytes), width=target_w, height=target_h)
            img.hAlign = "CENTER"

            # Image inside card
            tbl_img = Table([[img]], colWidths=[CW])
            tbl_img.setStyle(TableStyle([
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ]))
            
            img_card = make_card(tbl_img, border_color=BLUE, padding=10)
            story.append(img_card)
            story.append(Spacer(1, 0.2 * cm))
            story.append(Paragraph(
                "The waterfall chart above shows how individual feature attributions push the model output "
                "from the base expected value to the final prediction score. Features shown in red increase "
                "the default risk, while features in blue decrease it.",
                PS_CAP
            ))
        except Exception as img_err:
            logger.warning("Could not embed SHAP waterfall image in PDF: %s", img_err)
            story.append(Paragraph("SHAP waterfall image could not be embedded in this report.", PS_BODY))

    # -- Build Document --------------------------------------------------------
    doc.build(story, onFirstPage=draw_page_bg, onLaterPages=draw_page_bg)
    out.seek(0)
    return out.read()


def render_predict_page() -> None:
    """
    Render the Credit Assessment page layout and prediction logic.

    Flow:
      1. Load ML pipeline resources (cached)
      2. Display borrower profile input form
      3. On submit: validate  load animation  infer  explain  recommend  export
      4. Before submit: display professional empty state placeholder
    """
    st.markdown('<div class="fade-in-section">', unsafe_allow_html=True)

    # -- Load pipeline resources (cached) --------------------------------------
    try:
        model, preprocessor, explainer, feature_names = load_pipeline_resources()
    except Exception as e:
        logger.error("Pipeline load error: %s", e, exc_info=True)
        st.error(
            " The prediction engine could not be loaded. "
            "Please ensure the backend training pipeline has been executed successfully."
        )
        st.info("Run `python backend/main.py` to generate the required model artifacts.")
        return

    # -- Input Form ------------------------------------------------------------
    with st.form("credit_form"):
        col_form1, col_form2 = st.columns(2)

        with col_form1:
            st.markdown("### Borrower Profile")
            age = st.slider("Age (Years)", min_value=18, max_value=90, value=35)
            sex = st.selectbox("Sex", options=["male", "female"])
            job = st.selectbox(
                "Job Classification",
                options=[0, 1, 2, 3],
                format_func=lambda x: {
                    0: "0  -  Unskilled Non-Resident",
                    1: "1  -  Unskilled Resident",
                    2: "2  -  Skilled Employee",
                    3: "3  -  Highly Skilled / Management"
                }[x]
            )
            housing = st.selectbox("Housing Type", options=["own", "rent", "free"])

        with col_form2:
            st.markdown("### Loan Details")
            credit_amount = st.number_input(
                "Requested Credit Amount ($)",
                min_value=100, max_value=25000, value=3000, step=100
            )
            duration = st.slider("Repayment Term (Months)", min_value=4, max_value=72, value=24)
            purpose = st.selectbox(
                "Purpose of Loan",
                options=["car", "education", "furniture/equipment", "radio/TV",
                         "business", "domestic appliances", "repairs", "vacation/others"]
            )
            saving_accounts = st.selectbox(
                "Savings Account Balance",
                options=["little", "moderate", "quite rich", "rich", "not available"]
            )
            checking_account = st.selectbox(
                "Checking Account Balance",
                options=["little", "moderate", "rich", "not available"]
            )

        submit_btn = st.form_submit_button("Predict Credit Risk", use_container_width=True)

    # -- Empty State (before any prediction) ----------------------------------
    if not submit_btn:
        render_empty_state()
        st.markdown('</div>', unsafe_allow_html=True)
        return

    # -- Loading Animation -----------------------------------------------------
    status_placeholder = st.empty()
    with status_placeholder.container():
        with st.status("Running Credit Risk Assessment...", expanded=True) as status:
            st.write("Validating borrower information...")
            time.sleep(0.35)
            st.write("Generating prediction...")
            time.sleep(0.35)
            st.write("Computing SHAP explanations...")
            time.sleep(0.35)
            st.write("Preparing risk mitigation recommendations...")
            time.sleep(0.25)
            status.update(label="Assessment Complete", state="complete", expanded=False)
    status_placeholder.empty()

    start_time = time.time()

    # -- Build raw input DataFrame ---------------------------------------------
    raw_input_dict = {
        "Age": [age],
        "Sex": [sex],
        "Job": [job],
        "Housing": [housing],
        "Saving accounts": [np.nan if saving_accounts == "not available" else saving_accounts],
        "Checking account": [np.nan if checking_account == "not available" else checking_account],
        "Credit amount": [credit_amount],
        "Duration": [duration],
        "Purpose": [purpose]
    }
    df_raw = pd.DataFrame(raw_input_dict)

    # -- Preprocessing ---------------------------------------------------------
    try:
        df_sex = encode_binary_sex(df_raw)
        df_engineered = apply_all_features(df_sex)
        X_processed = preprocessor.transform(df_engineered)
    except Exception as e:
        logger.error("Preprocessing error: %s", e, exc_info=True)
        st.error(" Unable to process the borrower information. Please verify the entered values and try again.")
        return

    # -- Model Inference -------------------------------------------------------
    try:
        y_pred = model.predict(X_processed)[0]
        y_prob = model.predict_proba(X_processed)[0][1]
    except Exception as e:
        logger.error("Model inference error: %s", e, exc_info=True)
        st.error(" The prediction engine encountered an error. Please try again or contact support.")
        return

    elapsed_ms = (time.time() - start_time) * 1000

    # -- SHAP Explainability ---------------------------------------------------
    shap_values_single = None
    contributions_df = pd.DataFrame(columns=["Feature", "SHAP Value", "Abs SHAP", "Impact"])
    try:
        shap_values_single = explainer(X_processed)
        if len(shap_values_single.shape) == 3:
            shap_values_single = shap_values_single[:, :, 1]
        shap_values_single.feature_names = feature_names

        single_shap_vals = shap_values_single.values[0]
        contributions = [
            {
                "Feature": name,
                "SHAP Value": val,
                "Abs SHAP": abs(val),
                "Impact": "Increases Risk" if val > 0 else "Decreases Risk"
            }
            for name, val in zip(feature_names, single_shap_vals)
        ]
        contributions_df = (
            pd.DataFrame(contributions)
            .sort_values(by="Abs SHAP", ascending=False)
            .reset_index(drop=True)
        )
    except Exception as e:
        logger.error("SHAP explanation error: %s", e, exc_info=True)
        st.warning("SHAP explanations could not be generated for this prediction. Results are still valid.")

    # -- Risk Interpretation ---------------------------------------------------
    if y_prob < 0.35:
        risk_level = "Low Risk"
        risk_color = "#22C55E"
        recommended_action = "Approve Loan"
    elif y_prob <= 0.65:
        risk_level = "Medium Risk"
        risk_color = "#F59E0B"
        recommended_action = "Refer to Manager"
    else:
        risk_level = "High Risk"
        risk_color = "#EF4444"
        recommended_action = "Reject Credit"

    confidence = y_prob if y_pred == 1 else (1.0 - y_prob)
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # -- Recommendations -------------------------------------------------------
    engineered_dict = df_engineered.iloc[0].to_dict()
    recs = generate_recommendations(raw_input_dict, engineered_dict)

    # -- Prediction Results KPI Cards ------------------------------------------
    st.markdown("### Prediction Results")
    st.markdown("---")

    col_kpi1, col_kpi2, col_kpi3, col_kpi4, col_kpi5 = st.columns(5)
    with col_kpi1:
        st.markdown(render_kpi_card("Risk Category", risk_level, risk_color), unsafe_allow_html=True)
    with col_kpi2:
        st.markdown(render_kpi_card("Probability", f"{y_prob * 100:.1f}%", risk_color), unsafe_allow_html=True)
    with col_kpi3:
        st.markdown(render_kpi_card("Confidence Score", f"{confidence * 100:.1f}%", "#3B82F6"), unsafe_allow_html=True)
    with col_kpi4:
        st.markdown(render_kpi_card("Recommended Action", recommended_action, risk_color), unsafe_allow_html=True)
    with col_kpi5:
        st.markdown(render_kpi_card("Assessment Timestamp", now_str, "#94A3B8"), unsafe_allow_html=True)

    # -- SHAP Explanation (Feature Table + Waterfall Plot) ---------------------
    st.markdown("### Prediction Explanation")
    col_shap1, col_shap2 = st.columns([1, 1])

    waterfall_buf = None  # Will hold PNG bytes for download

    with col_shap1:
        with st.container(border=True):
            st.markdown("### Feature Contribution")
            st.write("Marginal impacts on model decision outcomes.")
            if not contributions_df.empty:
                st.dataframe(
                    contributions_df.head(5)[["Feature", "SHAP Value", "Impact"]],
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("SHAP contributions are not available for this prediction.")

    with col_shap2:
        with st.container(border=True):
            st.markdown("### Local Explanation")
            if shap_values_single is not None:
                fig, ax = plt.subplots(figsize=(12, 8), dpi=300)
                shap.plots.waterfall(shap_values_single[0], max_display=6, show=False)

                ax = plt.gca()
                fig.patch.set_facecolor("#1E293B")
                ax.set_facecolor("#1E293B")
                ax.xaxis.label.set_color("#F8FAFC")
                ax.xaxis.label.set_fontsize(15)
                ax.yaxis.label.set_color("#F8FAFC")
                ax.yaxis.label.set_fontsize(15)
                ax.tick_params(axis="x", colors="#94A3B8", labelsize=13)
                ax.tick_params(axis="y", colors="#F8FAFC", labelsize=13)
                for text in ax.texts:
                    text.set_color("#F8FAFC")
                    text.set_fontsize(13)
                for spine in ax.spines.values():
                    spine.set_color((1.0, 1.0, 1.0, 0.15))
                plt.title("Feature Contribution Waterfall", fontsize=20, fontweight="bold",
                           color="#F8FAFC", pad=12)

                # Save to buffer for download before displaying
                waterfall_buf = io.BytesIO()
                plt.savefig(waterfall_buf, format="png", bbox_inches="tight",
                            facecolor="#1E293B", dpi=150)
                waterfall_buf.seek(0)

                st.pyplot(fig, clear_figure=True)
                plt.close(fig)
            else:
                st.info("SHAP waterfall plot is not available for this prediction.")

    # -- Risk Mitigation Recommendations --------------------------------------
    st.markdown("### Risk Mitigation Recommendations")
    for r in recs:
        st.markdown(render_recommendation_card(r), unsafe_allow_html=True)

    st.write("")
    st.write("")

    # -- Decision Summary ------------------------------------------------------
    render_decision_summary_section(
        risk_level=risk_level,
        y_prob=y_prob,
        confidence=confidence,
        contributions_df=contributions_df,
        recs=recs
    )

    # -- Export Results --------------------------------------------------------
    st.markdown("### Export Results")
    with st.container(border=True):
        st.markdown(
            "<div style='font-size:0.85rem;color:#94A3B8;margin-bottom:16px;'>"
            "Download the prediction report and SHAP explanation for your records or audit trail."
            "</div>",
            unsafe_allow_html=True
        )
        col_dl1, col_dl2, col_dl3 = st.columns(3)

        # CSV Export
        with col_dl1:
            csv_bytes = build_export_csv(
                age, sex, job, housing, credit_amount, duration,
                purpose, saving_accounts, checking_account,
                risk_level, y_prob, confidence, recommended_action,
                contributions_df, now_str
            )
            st.download_button(
                label=" Download Report (CSV)",
                data=csv_bytes,
                file_name=f"credit_assessment_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )

        # SHAP PNG Export
        with col_dl2:
            if waterfall_buf is not None:
                st.download_button(
                    label=" Download SHAP Chart (PNG)",
                    data=waterfall_buf,
                    file_name=f"shap_waterfall_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                    mime="image/png",
                    use_container_width=True
                )
            else:
                st.button("SHAP Chart Unavailable", disabled=True, use_container_width=True)

        # PDF Export
        with col_dl3:
            try:
                pdf_bytes = build_export_pdf(
                    age, sex, job, housing, credit_amount, duration,
                    purpose, saving_accounts, checking_account,
                    risk_level, y_prob, confidence, recommended_action,
                    contributions_df, recs, waterfall_buf, now_str
                )
                st.download_button(
                    label=" Download Full Report (PDF)",
                    data=pdf_bytes,
                    file_name=f"credit_assessment_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )
            except Exception as e:
                logger.error("PDF generation error: %s", e, exc_info=True)
                st.error("Unable to generate PDF report. Please try again.")

    st.markdown('</div>', unsafe_allow_html=True)
