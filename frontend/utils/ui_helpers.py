"""
utils/ui_helpers.py
-------------------
Shared UI rendering helpers used across all frontend pages.
Centralizes common components to eliminate code duplication and ensure
consistent styling across the Enterprise Credit Risk Assessment Platform.
"""

def render_kpi_card(label: str, value: str, color_accent: str = "#3B82F6", tooltip: str = "") -> str:
    """
    Generate an HTML string for a premium dark-themed KPI card.

    Parameters
    ----------
    label : str
        The label text shown below the value (displayed in uppercase).
    value : str
        The primary metric value shown prominently at the top.
    color_accent : str
        The top border accent color (hex). Defaults to blue.
    tooltip : str
        Optional tooltip text shown on hover over the label. Defaults to empty.

    Returns
    -------
    str
        HTML string for st.markdown with unsafe_allow_html=True.
    """
    title_attr = f' title="{tooltip}"' if tooltip else ""
    return f"""
    <div style="background-color: #1E293B; border: 1px solid #334155; border-top: 3px solid {color_accent}; border-radius: 12px; padding: 18px 20px; min-height: 100px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.15); display: flex; flex-direction: column; justify-content: center;">
        <div style="font-size: 1.6rem; font-weight: 700; color: #F8FAFC; letter-spacing: -0.02em; line-height: 1.2; margin-bottom: 4px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">{value}</div>
        <div style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600; cursor: default;"{title_attr}>{label}</div>
    </div>
    """
