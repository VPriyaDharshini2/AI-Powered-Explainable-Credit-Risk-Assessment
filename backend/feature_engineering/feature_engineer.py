"""
feature_engineering/feature_engineer.py
-----------------------------------------
Domain-driven feature engineering for the German Credit Risk Dataset.

New features are derived from existing columns using financial domain knowledge.
All feature names are explicit and documented to support SHAP interpretability.

Features Created
----------------
1. ``loan_duration_ratio``    – Credit amount / Duration (monthly repayment proxy).
2. ``age_group``              – Binned age: Young (<30)=0, Middle (30–50)=1, Senior (>50)=2.
3. ``employment_stability``   – Directly sourced from ``Job`` (ordinal 0–3); renamed for clarity.
4. ``savings_checking_score`` – Sum of encoded saving + checking account richness scores (0–7).
5. ``housing_risk_score``     – Housing type risk: own=0, rent=1, free=2.

All functions are pure (no in-place mutation); they receive and return DataFrames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)

# ── Ordinal maps used for scoring ─────────────────────────────────────────────
_SAVING_MAP: dict[str, int] = {
    "little": 1,
    "moderate": 2,
    "quite rich": 3,
    "rich": 4,
}

_CHECKING_MAP: dict[str, int] = {
    "little": 1,
    "moderate": 2,
    "rich": 3,
}

_HOUSING_MAP: dict[str, int] = {
    "own": 0,
    "rent": 1,
    "free": 2,
}


def add_loan_duration_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the monthly repayment proxy: ``Credit amount / Duration``.

    A higher ratio indicates a larger monthly burden relative to the loan term,
    which correlates with higher default risk.

    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame containing ``Credit amount`` and ``Duration``.

    Returns
    -------
    pd.DataFrame
        DataFrame with new column ``loan_duration_ratio``.
    """
    df = df.copy()
    # Guard against zero duration (should not exist in data, but defensive coding)
    df["loan_duration_ratio"] = df["Credit amount"] / df["Duration"].replace(0, np.nan)
    df["loan_duration_ratio"] = df["loan_duration_ratio"].fillna(df["loan_duration_ratio"].median())
    logger.debug("Feature added: loan_duration_ratio")
    return df


def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bin the ``Age`` column into three ordinal groups.

    | Group  | Age Range | Encoded Value |
    |--------|-----------|---------------|
    | Young  | < 30      | 0             |
    | Middle | 30 – 50   | 1             |
    | Senior | > 50      | 2             |

    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame containing ``Age``.

    Returns
    -------
    pd.DataFrame
        DataFrame with new column ``age_group``.
    """
    df = df.copy()
    df["age_group"] = pd.cut(
        df["Age"],
        bins=[0, 29, 50, 200],
        labels=[0, 1, 2],
    ).astype(int)
    logger.debug("Feature added: age_group")
    return df


def add_employment_stability(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename ``Job`` as ``employment_stability`` for semantic clarity.

    The ``Job`` column is already an ordinal integer (0 = unskilled non-resident,
    1 = unskilled resident, 2 = skilled, 3 = highly skilled). Renaming it makes
    the feature's business meaning explicit in SHAP plots.

    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame containing ``Job``.

    Returns
    -------
    pd.DataFrame
        DataFrame with new column ``employment_stability`` (``Job`` retained for pipeline).
    """
    df = df.copy()
    df["employment_stability"] = df["Job"]
    logger.debug("Feature added: employment_stability")
    return df


def add_savings_checking_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine saving and checking account richness into a single composite score.

    Score = saving_score (1–4) + checking_score (1–3).
    Missing values are treated as the minimum score (1) — i.e., no account = poor.

    Higher scores indicate greater financial liquidity, which is associated with
    lower credit risk.

    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame containing ``Saving accounts`` and ``Checking account``.

    Returns
    -------
    pd.DataFrame
        DataFrame with new column ``savings_checking_score``.
    """
    df = df.copy()
    saving_score = df["Saving accounts"].map(_SAVING_MAP).fillna(0).astype(int)
    checking_score = df["Checking account"].map(_CHECKING_MAP).fillna(0).astype(int)
    df["savings_checking_score"] = saving_score + checking_score
    logger.debug("Feature added: savings_checking_score")
    return df


def add_housing_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map the ``Housing`` column to an ordinal risk score.

    | Housing | Risk Score | Rationale                                       |
    |---------|------------|-------------------------------------------------|
    | own     | 0          | Owns property — lower risk                      |
    | rent    | 1          | Monthly obligations — moderate risk             |
    | free    | 2          | No fixed address / subsidised — higher risk      |

    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame containing ``Housing``.

    Returns
    -------
    pd.DataFrame
        DataFrame with new column ``housing_risk_score``.
    """
    df = df.copy()
    df["housing_risk_score"] = (
        df["Housing"].map(_HOUSING_MAP).fillna(1).astype(int)
    )
    logger.debug("Feature added: housing_risk_score")
    return df


def apply_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all feature engineering transformations in sequence.

    This is the primary entry point for the feature engineering module.
    Functions are chained so that each receives the output of the previous.

    Parameters
    ----------
    df : pd.DataFrame
        Raw or cleaned feature DataFrame (before preprocessing pipeline).

    Returns
    -------
    pd.DataFrame
        Feature DataFrame enriched with all 5 engineered features.
    """
    logger.info("Applying feature engineering transformations ...")
    df = add_loan_duration_ratio(df)
    df = add_age_group(df)
    df = add_employment_stability(df)
    df = add_savings_checking_score(df)
    df = add_housing_risk_score(df)

    new_cols = [
        "loan_duration_ratio",
        "age_group",
        "employment_stability",
        "savings_checking_score",
        "housing_risk_score",
    ]
    logger.info(
        "Feature engineering complete. New columns added: %s", new_cols
    )
    return df
