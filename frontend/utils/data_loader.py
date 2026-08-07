"""
utils/data_loader.py
--------------------
Helper module to load and cache models, dataset splits, predictions, and SHAP importances
to avoid redundant computations across different frontend pages.
"""

import sys
from pathlib import Path
import streamlit as st
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Setup paths to ensure backend can be loaded
FRONTEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = FRONTEND_DIR.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

try:
    from preprocessing.preprocessor import load_data, encode_binary_sex
    from feature_engineering.feature_engineer import apply_all_features
    from utils.config import (
        BEST_MODEL_PATH,
        PREPROCESSOR_PIPELINE_PATH,
        SHAP_EXPLAINER_PATH,
        FEATURE_NAMES_PATH,
        RANDOM_SEED,
        TEST_SIZE,
        TARGET_COLUMN
    )
except ImportError as e:
    st.error(f"Failed to import backend modules inside data_loader: {e}")

@st.cache_resource
def load_cached_pipeline_data():
    """
    Load resources, re-split validation dataset, and pre-calculate SHAP values and predictions.
    Cached resource to prevent reprocessing on every hot reload or page toggle.
    """
    # 1. Load joblib artifacts
    model = joblib.load(BEST_MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PIPELINE_PATH)
    explainer = joblib.load(SHAP_EXPLAINER_PATH)
    feature_names = joblib.load(FEATURE_NAMES_PATH)

    # 2. Load dataset and run exact split
    df = load_data()
    y = df[TARGET_COLUMN].map({"good": 0, "bad": 1})
    X_raw = df.drop(columns=[TARGET_COLUMN]).copy()
    X_raw = encode_binary_sex(X_raw)
    X_engineered = apply_all_features(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X_engineered,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    X_test_proc = preprocessor.transform(X_test)
    y_test_vals = y_test.values

    # 3. Compute predictions
    y_pred = model.predict(X_test_proc)
    y_proba = model.predict_proba(X_test_proc)[:, 1]

    # 4. Compute SHAP importances
    shap_values = explainer(X_test_proc)
    if len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, 1]
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": mean_abs_shap
    })
    importance_df = importance_df.sort_values(by="Importance", ascending=True)

    return {
        "model": model,
        "preprocessor": preprocessor,
        "explainer": explainer,
        "feature_names": feature_names,
        "X_test_proc": X_test_proc,
        "y_test": y_test_vals,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "importance_df": importance_df
    }
