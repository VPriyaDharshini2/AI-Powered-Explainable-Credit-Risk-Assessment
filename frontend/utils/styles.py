"""
utils/styles.py
---------------
Custom CSS overrides to transform the Streamlit app into an enterprise dark-theme banking dashboard.
"""

import streamlit as st

def inject_banking_css() -> None:
    """
    Inject custom CSS rules to override default Streamlit styles,
    enforcing a dark-theme dashboard with custom fonts, glassmorphism cards,
    animations, and button hover states.
    """
    css = """
    <style>
        /* Modern font import */
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

        /* Global Reset */
        html, body, [class*="css"], .stApp {
            font-family: 'Plus Jakarta Sans', sans-serif;
            background-color: #0F172A !important;
            color: #F8FAFC !important;
        }

        /* Minimize top padding to 1.5rem and set uniform side padding */
        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
        }

        /* Hide Streamlit default developer elements */
        [data-testid="stHeader"] {
            display: none !important;
        }
        footer {
            display: none !important;
        }
        #MainMenu {
            display: none !important;
        }
        div[data-testid="stConnectionStatus"] {
            display: none !important;
        }
        [data-testid="stStatusWidget"] {
            display: none !important;
        }
        .stDeployButton {
            display: none !important;
        }

        /* Sidebar Styling */
        [data-testid="stSidebar"] {
            background-color: #111827 !important;
            border-right: 1px solid #334155 !important;
        }
        [data-testid="stSidebar"] [class*="css"] {
            background-color: #111827 !important;
        }
        [data-testid="stSidebar"] .stRadio > label {
            display: none !important;
        }
        /* Hide default Streamlit sidebar navigation selector */
        [data-testid="stSidebarNav"] {
            display: none !important;
        }
        /* Remove top padding / spacing above logo */
        [data-testid="stSidebarHeader"] {
            display: none !important;
        }
        [data-testid="stSidebarContent"] {
            padding-top: 1.5rem !important;
        }
        div[data-testid="stSidebarUserContent"] {
            padding-top: 0 !important;
        }

        /* Custom Navigation Tiles for st.sidebar.radio */
        div[role="radiogroup"] {
            display: flex !important;
            flex-direction: column !important;
            gap: 6px !important;
            padding: 0 !important;
            background-color: transparent !important;
        }
        div[role="radiogroup"] label {
            display: flex !important;
            align-items: center !important;
            padding: 12px 16px !important;
            margin: 0 !important;
            border-radius: 12px !important;
            background-color: transparent !important;
            border: 1px solid transparent !important;
            color: #94A3B8 !important;
            font-size: 16px !important;
            font-weight: 500 !important;
            cursor: pointer !important;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
        }
        /* Hide the radio circle icon wrapper */
        div[role="radiogroup"] label > div:first-child {
            display: none !important;
        }
        /* Style the markdown inside each label */
        div[role="radiogroup"] label [data-testid="stMarkdownContainer"] p {
            margin: 0 !important;
            display: flex !important;
            align-items: center !important;
            gap: 12px !important;
            font-size: 16px !important;
            font-weight: 500 !important;
            line-height: 1.2 !important;
        }
        /* Active Radio Option */
        div[role="radiogroup"] label:has(input:checked) {
            background-color: #1E293B !important;
            color: #F8FAFC !important;
            font-weight: 600 !important;
            border-left: 4px solid #3B82F6 !important;
        }
        div[role="radiogroup"] label:has(input:checked) [data-testid="stMarkdownContainer"] p {
            color: #F8FAFC !important;
            font-weight: 600 !important;
        }
        /* Hover states */
        div[role="radiogroup"] label:hover {
            background-color: rgba(255, 255, 255, 0.03) !important;
            color: #F8FAFC !important;
        }
        div[role="radiogroup"] label:has(input:checked):hover {
            background-color: #1E293B !important;
        }

        /* Premium Dark Cards & Native Streamlit Containers */
        .banking-card, div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #1E293B !important;
            border: 1px solid #334155 !important;
            border-radius: 12px !important;
            padding: 24px !important;
            margin-bottom: 20px !important;
            transition: all 0.2s ease !important;
        }
        .banking-card:hover, div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            border-color: #3B82F6 !important;
        }

        /* Typography spacing & size limits */
        h1, h2, h3, h4, h5, h6 {
            color: #F8FAFC !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em !important;
            margin-bottom: 0.5rem !important;
            margin-top: 0.5rem !important;
        }
        h1 { font-size: 1.8rem !important; margin-bottom: 1rem !important; }
        h2 { font-size: 1.3rem !important; }
        h3 {
            font-size: 1.1rem !important;
            font-weight: 700 !important;
            color: #3B82F6 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.05em !important;
            margin-top: 24px !important;
            margin-bottom: 12px !important;
        }

        /* Metric elements style overrides */
        [data-testid="stMetricValue"] {
            font-size: 1.8rem !important;
            font-weight: 700 !important;
            color: #F8FAFC !important;
            letter-spacing: -0.03em !important;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.75rem !important;
            color: #94A3B8 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.05em !important;
            font-weight: 600 !important;
        }
        [data-testid="stMetric"] {
            background-color: #1E293B !important;
            border: 1px solid #334155 !important;
            border-radius: 12px !important;
            padding: 16px 20px !important;
            transition: all 0.2s ease !important;
        }
        [data-testid="stMetric"]:hover {
            border-color: #3B82F6 !important;
        }

        /* Form Controls Customization */
        div[data-baseweb="select"] {
            background-color: #1E293B !important;
            border-color: #334155 !important;
            border-radius: 8px !important;
        }
        input[data-testid="stTextInputRootElement"] {
            background-color: #1E293B !important;
            border-color: #334155 !important;
        }
        div[data-baseweb="input"] {
            background-color: #1E293B !important;
            border-color: #334155 !important;
        }
        input {
            color: #F8FAFC !important;
        }

        /* stButton Customization */
        .stButton > button {
            background-color: #3B82F6 !important;
            color: #F8FAFC !important;
            border-radius: 8px !important;
            border: 1px solid #3B82F6 !important;
            font-weight: 600 !important;
            padding: 10px 24px !important;
            font-size: 0.95rem !important;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
            box-shadow: 0 4px 6px -1px rgba(59, 130, 246, 0.2) !important;
        }
        .stButton > button:hover {
            background-color: #2563EB !important;
            border-color: #2563EB !important;
            transform: translateY(-1px) !important;
            box-shadow: 0 10px 15px -3px rgba(59, 130, 246, 0.3) !important;
        }
        .stButton > button:active {
            transform: translateY(1px) !important;
        }

        /* Advisory recommendations cards */
        .advisory-card {
            background-color: #1E293B !important;
            border: 1px solid #334155 !important;
            border-left: 4px solid #3B82F6 !important;
            border-radius: 4px 12px 12px 4px !important;
            padding: 18px !important;
            margin-bottom: 14px !important;
            transition: all 0.2s ease !important;
        }
        .advisory-card:hover {
            transform: translateX(4px) !important;
            border-color: #334155 !important;
            border-left-width: 6px !important;
        }
        .advisory-card.warning {
            border-left-color: #F59E0B !important;
        }
        .advisory-card.success {
            border-left-color: #22C55E !important;
        }
        .advisory-card.danger {
            border-left-color: #EF4444 !important;
        }
        .advisory-title {
            font-weight: 700 !important;
            font-size: 0.95rem !important;
            color: #F8FAFC !important;
            margin-bottom: 4px !important;
        }
        .advisory-text {
            font-size: 0.85rem !important;
            color: #94A3B8 !important;
            line-height: 1.4 !important;
        }

        /* Custom Risk indicators */
        .risk-gauge-container {
            text-align: center !important;
            padding: 16px !important;
            background-color: #111827 !important;
            border: 1px solid #334155 !important;
            border-radius: 12px !important;
            margin-bottom: 20px !important;
        }

        /* Table custom look */
        table {
            background-color: #1E293B !important;
            color: #F8FAFC !important;
            border: 1px solid #334155 !important;
            border-collapse: collapse !important;
            border-radius: 8px !important;
            overflow: hidden !important;
            width: 100% !important;
        }
        th {
            background-color: #111827 !important;
            color: #94A3B8 !important;
            font-weight: 600 !important;
            text-transform: uppercase !important;
            font-size: 0.75rem !important;
            padding: 12px 16px !important;
            border-bottom: 1px solid #334155 !important;
        }
        td {
            padding: 12px 16px !important;
            border-bottom: 1px solid #334155 !important;
            font-size: 0.85rem !important;
        }
        tr:hover {
            background-color: #222938 !important;
        }

        /* Expanders overrides */
        .streamlit-expanderHeader {
            background-color: #1E293B !important;
            border: 1px solid #334155 !important;
            border-radius: 8px !important;
            color: #F8FAFC !important;
        }
        .streamlit-expanderContent {
            background-color: #1E293B !important;
            border: 1px solid #334155 !important;
            border-top: none !important;
            border-radius: 0 0 8px 8px !important;
            padding: 16px !important;
        }

        /* Scrollable container for text outputs */
        .scrollable-code {
            max-height: 250px !important;
            overflow-y: auto !important;
            background-color: #111827 !important;
            border: 1px solid #334155 !important;
            border-radius: 8px !important;
            padding: 16px !important;
            font-family: monospace !important;
            font-size: 0.8rem !important;
            color: #94A3B8 !important;
        }

        /* Remove double block padding in Streamlit native containers */
        div[data-testid="stVerticalBlockBorderWrapper"] > div {
            padding: 0 !important;
        }

        /* Platform Overview custom standard cards */
        .overview-card {
            background-color: #1E293B !important;
            border: 1px solid #334155 !important;
            border-radius: 12px !important;
            padding: 24px !important;
            height: 220px !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: flex-start !important;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.15) !important;
            transition: all 200ms ease-in-out !important;
        }
        .overview-card:hover {
            border-color: #3B82F6 !important;
            box-shadow: 0 0 8px rgba(59, 130, 246, 0.4) !important;
        }
        .overview-card-title {
            font-size: 1.15rem !important;
            font-weight: 700 !important;
            color: #F8FAFC !important;
            margin-bottom: 12px !important;
            display: flex !important;
            align-items: center !important;
            gap: 8px !important;
            line-height: 1.2 !important;
            height: 48px !important;
        }
        .overview-card-desc {
            font-size: 0.85rem !important;
            color: #94A3B8 !important;
            line-height: 1.45 !important;
            margin: 0 !important;
        }

        /* Business Benefits custom centered cards */
        .benefit-card {
            background-color: #1E293B !important;
            border: 1px solid #334155 !important;
            border-radius: 12px !important;
            padding: 24px !important;
            height: 180px !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: center !important;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.15) !important;
            transition: all 200ms ease-in-out !important;
        }
        .benefit-card:hover {
            border-color: #3B82F6 !important;
            box-shadow: 0 0 8px rgba(59, 130, 246, 0.4) !important;
        }
        .benefit-card-title {
            font-size: 1.05rem !important;
            font-weight: 700 !important;
            color: #F8FAFC !important;
            margin-bottom: 14px !important;
            display: flex !important;
            align-items: center !important;
            gap: 10px !important;
            line-height: 1.2 !important;
        }
        .benefit-card-desc {
            font-size: 0.85rem !important;
            color: #94A3B8 !important;
            line-height: 1.5 !important;
            margin: 0 !important;
        }

        /* ── Accessibility: Visible Keyboard Focus States ───────────────────── */
        /* Streamlit buttons */
        button:focus-visible,
        [data-testid="stButton"] button:focus-visible {
            outline: 2px solid #3B82F6 !important;
            outline-offset: 2px !important;
            box-shadow: 0 0 0 4px rgba(59, 130, 246, 0.25) !important;
        }

        /* Sidebar radio navigation items */
        [data-testid="stSidebar"] label:focus-within {
            outline: 2px solid #3B82F6 !important;
            outline-offset: 2px !important;
            border-radius: 6px !important;
        }

        /* Download buttons */
        [data-testid="stDownloadButton"] button:focus-visible {
            outline: 2px solid #22C55E !important;
            outline-offset: 2px !important;
            box-shadow: 0 0 0 4px rgba(34, 197, 94, 0.25) !important;
        }

        /* Text inputs and number inputs */
        input:focus-visible,
        select:focus-visible,
        textarea:focus-visible {
            outline: 2px solid #3B82F6 !important;
            outline-offset: 1px !important;
        }

        /* Sliders */
        [data-testid="stSlider"] div[role="slider"]:focus-visible {
            outline: 2px solid #3B82F6 !important;
            outline-offset: 2px !important;
        }

        /* Selectbox */
        [data-testid="stSelectbox"] div[tabindex]:focus-visible {
            outline: 2px solid #3B82F6 !important;
            outline-offset: 2px !important;
        }

        /* Expander headers */
        [data-testid="stExpander"] summary:focus-visible {
            outline: 2px solid #3B82F6 !important;
            outline-offset: 2px !important;
            border-radius: 6px !important;
        }

        /* Animation class */
        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(12px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .fade-in-section {
            animation: fadeUp 0.4s cubic-bezier(0.16, 1, 0.3, 1) forwards !important;
        }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
