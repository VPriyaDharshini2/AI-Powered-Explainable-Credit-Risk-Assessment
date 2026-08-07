"""
preprocessing/preprocessor.py
------------------------------
Complete data preprocessing pipeline for the German Credit Risk Dataset.

Responsibilities
----------------
* Load the raw CSV dataset.
* Detect and report missing values.
* Remove duplicate rows.
* Impute missing values (median for numeric, mode for categorical).
* Encode categorical features:
    - Ordinal encoding for ordered categories (Saving accounts, Checking account).
    - Binary encoding for Sex (male=1, female=0).
    - One-Hot encoding for nominal categories (Housing, Purpose).
* Scale numeric features with StandardScaler.
* Separate and binary-encode the target variable (good=0, bad=1).
* Expose a reusable sklearn Pipeline that bundles imputation + encoding + scaling.

All transformers are returned alongside the processed data so they can be
persisted and reused during inference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)
from typing import Tuple

from utils.config import DATASET_PATH, TARGET_COLUMN
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Ordered category mappings ─────────────────────────────────────────────────
SAVING_ORDER: list[str] = ["little", "moderate", "quite rich", "rich"]
CHECKING_ORDER: list[str] = ["little", "moderate", "rich"]

# ── Column groupings ──────────────────────────────────────────────────────────
NUMERIC_COLS: list[str] = ["Age", "Job", "Credit amount", "Duration"]
ORDINAL_SAVING_COL: list[str] = ["Saving accounts"]
ORDINAL_CHECKING_COL: list[str] = ["Checking account"]
BINARY_COL: str = "Sex"
OHE_COLS: list[str] = ["Housing", "Purpose"]


# ── Individual helpers ────────────────────────────────────────────────────────

def load_data(path: str | None = None) -> pd.DataFrame:
    """
    Load the German Credit Risk CSV into a DataFrame.

    Drops any unnamed index columns produced by ``df.to_csv(index=True)``.

    Parameters
    ----------
    path : str | None
        Absolute path to the CSV file.  Defaults to ``DATASET_PATH`` from config.

    Returns
    -------
    pd.DataFrame
        Raw dataset.
    """
    file_path = path or DATASET_PATH
    logger.info("Loading dataset from: %s", file_path)
    df = pd.read_csv(file_path)

    # Drop accidental index columns (e.g., 'Unnamed: 0')
    unnamed = [c for c in df.columns if c.startswith("Unnamed")]
    if unnamed:
        df.drop(columns=unnamed, inplace=True)
        logger.debug("Dropped unnamed index columns: %s", unnamed)

    logger.info("Dataset loaded — shape: %s", df.shape)
    return df


def detect_and_report_missing(df: pd.DataFrame) -> pd.Series:
    """
    Compute and log missing value counts per column.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame (may contain NaN / 'NA' strings).

    Returns
    -------
    pd.Series
        Column-wise missing value counts (only columns with > 0 missing).
    """
    # Replace literal 'NA' strings with numpy NaN
    df.replace("NA", np.nan, inplace=True)

    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if missing.empty:
        logger.info("No missing values detected.")
    else:
        logger.info("Missing values detected:\n%s", missing.to_string())

    return missing


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows from the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with duplicates removed.
    """
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    logger.info("Removed %d duplicate row(s). Remaining rows: %d", removed, len(df))
    return df


def separate_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extract the target column from the DataFrame and binary-encode it.

    Encoding: ``good`` → 0 (Low Risk), ``bad`` → 1 (High Risk).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the target column.

    Returns
    -------
    Tuple[pd.DataFrame, pd.Series]
        Feature DataFrame ``X`` and binary target Series ``y``.
    """
    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"Target column '{TARGET_COLUMN}' not found in DataFrame.")

    y = df[TARGET_COLUMN].map({"good": 0, "bad": 1})
    X = df.drop(columns=[TARGET_COLUMN])
    logger.info(
        "Target separated — class distribution: %s",
        y.value_counts().to_dict(),
    )
    return X, y


def encode_binary_sex(X: pd.DataFrame) -> pd.DataFrame:
    """
    Binary-encode the ``Sex`` column in-place (male=1, female=0).

    Parameters
    ----------
    X : pd.DataFrame
        Feature DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with ``Sex`` encoded as 0/1.
    """
    X = X.copy()
    X[BINARY_COL] = X[BINARY_COL].map({"male": 1, "female": 0})
    logger.debug("Binary-encoded column: %s", BINARY_COL)
    return X


def build_preprocessing_pipeline() -> Tuple[Pipeline, ColumnTransformer]:
    """
    Construct a reusable sklearn ``Pipeline`` that performs:

    1. Median imputation for numeric columns.
    2. Mode imputation for categorical columns.
    3. Ordinal encoding for ``Saving accounts`` and ``Checking account``.
    4. One-Hot encoding for ``Housing`` and ``Purpose``.
    5. Standard scaling for all numeric features.

    Returns
    -------
    Tuple[Pipeline, ColumnTransformer]
        The full sklearn ``Pipeline`` and the inner ``ColumnTransformer``
        (useful for extracting feature names post-fit).
    """
    # ── Numeric sub-pipeline ──────────────────────────────────────────────────
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # ── Ordinal sub-pipeline (Saving accounts) ────────────────────────────────
    ordinal_saving_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[SAVING_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    # ── Ordinal sub-pipeline (Checking account) ───────────────────────────────
    ordinal_checking_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[CHECKING_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    # ── One-Hot sub-pipeline (Housing, Purpose) ───────────────────────────────
    ohe_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    drop="first",
                ),
            ),
        ]
    )

    # ── Binary column (Sex) ───────────────────────────────────────────────────
    # Sex is pre-encoded to 0/1 before the pipeline; treat as numeric here.
    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    # ── Column Transformer ────────────────────────────────────────────────────
    col_transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_COLS),
            ("ordinal_saving", ordinal_saving_pipeline, ORDINAL_SAVING_COL),
            ("ordinal_checking", ordinal_checking_pipeline, ORDINAL_CHECKING_COL),
            ("ohe", ohe_pipeline, OHE_COLS),
            ("binary", binary_pipeline, [BINARY_COL]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    full_pipeline = Pipeline(
        steps=[
            ("col_transformer", col_transformer),
        ]
    )

    logger.info("Preprocessing pipeline built successfully.")
    return full_pipeline, col_transformer


def get_feature_names_after_pipeline(
    col_transformer: ColumnTransformer,
) -> list[str]:
    """
    Extract feature names from a fitted ``ColumnTransformer``.

    Parameters
    ----------
    col_transformer : ColumnTransformer
        A **fitted** ColumnTransformer instance.

    Returns
    -------
    list[str]
        Ordered list of output feature names.
    """
    feature_names: list[str] = []

    for name, transformer, columns in col_transformer.transformers_:
        if name == "remainder" or transformer == "drop":
            continue
        if hasattr(transformer, "get_feature_names_out"):
            feature_names.extend(transformer.get_feature_names_out())
        else:
            # Simple pipelines / passthrough: last step decides names
            last_step = transformer.steps[-1][1]
            if hasattr(last_step, "get_feature_names_out"):
                feature_names.extend(last_step.get_feature_names_out(columns))
            else:
                feature_names.extend(
                    columns if isinstance(columns, list) else [columns]
                )

    return feature_names


def run_preprocessing(
    path: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, Pipeline, ColumnTransformer, list[str], pd.DataFrame]:
    """
    End-to-end preprocessing orchestrator.

    Executes the full preprocessing sequence:
    load → detect missing → remove duplicates → encode binary →
    separate target → build + fit pipeline → transform features.

    Parameters
    ----------
    path : str | None
        Optional override for the dataset path.

    Returns
    -------
    Tuple containing:
    - ``X_raw`` : pd.DataFrame — raw feature DataFrame (pre-pipeline, post-cleaning)
    - ``y``     : pd.Series  — binary-encoded target series
    - ``pipeline`` : Pipeline — fitted sklearn Pipeline
    - ``col_transformer`` : ColumnTransformer — fitted inner transformer
    - ``feature_names`` : list[str] — output feature column names
    - ``df_clean`` : pd.DataFrame — cleaned full DataFrame (features + target)
    """
    # 1. Load
    df = load_data(path)

    # 2. Detect & replace missing values
    detect_and_report_missing(df)

    # 3. Remove duplicates
    df = remove_duplicates(df)

    # 4. Binary-encode Sex before pipeline (cleaner approach)
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X_raw = df[feature_cols].copy()
    X_raw = encode_binary_sex(X_raw)

    # Reattach target for reference
    df_clean = X_raw.copy()
    df_clean[TARGET_COLUMN] = df[TARGET_COLUMN].values

    # 5. Separate target
    y_series = df_clean[TARGET_COLUMN].map({"good": 0, "bad": 1})
    X_raw_no_target = df_clean.drop(columns=[TARGET_COLUMN])

    # 6. Build pipeline
    pipeline, col_transformer = build_preprocessing_pipeline()

    # 7. Fit + transform
    X_processed = pipeline.fit_transform(X_raw_no_target)

    # 8. Recover feature names
    feature_names = get_feature_names_after_pipeline(col_transformer)

    logger.info(
        "Preprocessing complete — X shape: %s, feature count: %d",
        X_processed.shape,
        len(feature_names),
    )

    return X_raw_no_target, y_series, pipeline, col_transformer, feature_names, df_clean
