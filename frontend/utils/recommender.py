"""
utils/recommender.py
--------------------
Rule-based recommendation engine for credit risk mitigation.
Analyzes user inputs and features to offer actionable advice to improve credit profiles.

Each recommendation dict contains:
  - title      : Short advisory title
  - message    : Business-friendly explanation
  - type       : 'success' | 'warning' | 'info'  (legacy, kept for compatibility)
  - severity   : 'critical' | 'high' | 'medium' | 'low'
  - why        : Why this factor matters for credit decisions
  - mitigation : Concrete steps the applicant can take
"""

import numpy as np

def generate_recommendations(inputs: dict, engineered_features: dict) -> list[dict]:
    """
    Generate tailored financial recommendations based on client profile characteristics
    and engineered feature scores. Handles lists and arrays defensively.

    Parameters
    ----------
    inputs : dict
        Raw client inputs from the dashboard form.
    engineered_features : dict
        Calculated domain features from feature_engineer.py.

    Returns
    -------
    list[dict]
        List of recommendation dictionaries, each with keys:
        'title', 'message', 'type', 'severity', 'why', 'mitigation'.
    """
    recommendations = []

    # Helper function to extract a scalar from list/array/tuple variables
    def get_scalar(key, default=0):
        val = inputs.get(key, default)
        if isinstance(val, (list, tuple, np.ndarray)):
            return val[0] if len(val) > 0 else default
        return val

    credit_amount = get_scalar("Credit amount", 0)
    saving_acc = get_scalar("Saving accounts", None)
    checking_acc = get_scalar("Checking account", None)
    duration = get_scalar("Duration", 0)
    job = get_scalar("Job", 2)

    # Helper function for engineered features
    def get_eng_scalar(key, default=0):
        val = engineered_features.get(key, default)
        if isinstance(val, (list, tuple, np.ndarray)):
            return val[0] if len(val) > 0 else default
        return val

    # 1. Credit amount / Debt burden
    if credit_amount > 5000:
        recommendations.append({
            "title": "Optimize Loan Amount",
            "message": f"The requested credit amount (${credit_amount:,}) is relatively high. Reducing the loan principal or offering a larger downpayment would lower default probability and interest burden.",
            "type": "warning",
            "severity": "high",
            "why": "Larger loan amounts increase the financial burden on the borrower and elevate the probability of default if income or savings do not support repayment.",
            "mitigation": "Reduce the requested loan amount by at least 20%, offer collateral, or increase the initial downpayment to demonstrate commitment."
        })

    # 2. Saving accounts liquidity
    if saving_acc in ["little", "not available", None, np.nan] or (isinstance(saving_acc, float) and np.isnan(saving_acc)):
        recommendations.append({
            "title": "Strengthen Savings Reserves",
            "message": "Savings account balance is low or not declared. Establishing a dedicated savings buffer can signal improved liquidity and decrease credit default risk.",
            "type": "warning",
            "severity": "high",
            "why": "Savings reserves act as an emergency buffer for loan repayment during income disruptions. Low savings significantly increase the likelihood of default.",
            "mitigation": "Build a minimum savings balance of 3 months of loan repayment value before reapplying. Regular savings deposits improve the credit profile."
        })
    elif saving_acc in ["quite rich", "rich"]:
        recommendations.append({
            "title": "Excellent Savings Buffer",
            "message": "Strong savings reserves act as a robust cushion against credit defaults and positively influence risk assessment.",
            "type": "success",
            "severity": "low",
            "why": "High savings balances demonstrate financial discipline and provide repayment security, reducing default risk significantly.",
            "mitigation": "Maintain the current savings level throughout the loan tenure to preserve the positive credit signal."
        })

    # 3. Checking account liquidity
    if checking_acc in ["little", "not available", None, np.nan] or (isinstance(checking_acc, float) and np.isnan(checking_acc)):
        recommendations.append({
            "title": "Establish Checking Liquidity",
            "message": "Checking account activity/reserves are low or unavailable. Routing monthly income through checking accounts can establish reliable transaction history.",
            "type": "warning",
            "severity": "medium",
            "why": "Checking account activity demonstrates active income management and provides lenders with evidence of consistent cash flow.",
            "mitigation": "Open or fund a primary checking account and route all monthly income through it for at least 3 months before the loan assessment."
        })
    elif checking_acc == "rich":
        recommendations.append({
            "title": "Strong Transaction History",
            "message": "Your checking account exhibits high liquidity, illustrating strong short-term repayment capabilities.",
            "type": "success",
            "severity": "low",
            "why": "High checking account liquidity demonstrates an active income stream and the ability to service monthly loan repayments.",
            "mitigation": "Continue maintaining healthy checking account activity throughout the loan duration."
        })

    # 4. Loan Duration
    if duration > 24:
        recommendations.append({
            "title": "Reduce Repayment Duration",
            "message": f"The requested term of {duration} months increases risk exposure. Restructuring to a shorter duration (e.g. 12 or 18 months) lowers interest costs and model default risk.",
            "type": "info",
            "severity": "medium",
            "why": "Longer loan terms accumulate more interest and expose the lender to economic uncertainty over an extended horizon, raising default probability.",
            "mitigation": f"Negotiate a shorter repayment window (12-18 months instead of {duration} months) or increase the monthly payment amount to reduce overall duration."
        })

    # 5. Employment Stability
    if job in [0, 1]:
        recommendations.append({
            "title": "Enhance Employment Stability",
            "message": "The applicant's employment classification is unskilled or non-resident. Verifying secondary income or providing co-signer guarantees can significantly bolster the credit profile.",
            "type": "warning",
            "severity": "high",
            "why": "Unskilled or non-resident employment status indicates a higher probability of income instability, which directly correlates with elevated credit default risk.",
            "mitigation": "Provide proof of secondary income, a co-signer with stable employment, or collateral assets to offset the employment risk signal."
        })
    elif job == 3:
        recommendations.append({
            "title": "High Job Qualification",
            "message": "Highly skilled professional status indicates stable earning potential, which supports repayment capacity.",
            "type": "success",
            "severity": "low",
            "why": "Highly skilled employment indicates income stability and reduced likelihood of employment disruption, lowering credit default risk.",
            "mitigation": "Maintain current employment status and provide payslips or tax certificates to formalize the qualification during the loan application."
        })

    # 6. Composite Score Recommendation (domain-specific from backend feature)
    sav_check_score = get_eng_scalar("savings_checking_score", 0)
    if sav_check_score <= 2:
        recommendations.append({
            "title": "Improve Composite Cash Flows",
            "message": "Combined liquid assets across savings and checking accounts are low. Building liquid capital should be prioritized before reapplying.",
            "type": "info",
            "severity": "medium",
            "why": "The composite liquidity score measures the combined financial buffer from both savings and checking accounts. A low score signals vulnerability to short-term financial shocks.",
            "mitigation": "Simultaneously build savings and maintain active checking balances. A composite improvement of at least 2 score points significantly reduces predicted risk."
        })

    # Fallback if profile is exceptionally clean
    if not recommendations:
        recommendations.append({
            "title": "Excellent Risk Profile",
            "message": "The client shows robust liquidity, stable tenure, and balanced credit terms. No immediate risk mitigations are required.",
            "type": "success",
            "severity": "low",
            "why": "All key financial indicators are within acceptable lending thresholds, demonstrating a strong and balanced credit profile.",
            "mitigation": "Maintain current financial discipline. Regular savings contributions and stable employment will further strengthen the credit profile over time."
        })

    return recommendations
