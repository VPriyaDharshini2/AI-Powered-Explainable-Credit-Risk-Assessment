"""
utils/config.py
---------------
Global configuration constants for the Credit Risk Prediction backend.
All path references, hyperparameters, and reproducibility seeds are
centralised here so that no values are hardcoded elsewhere.
"""

import os
from pathlib import Path

# ── Root paths ────────────────────────────────────────────────────────────────
BASE_DIR: Path = Path(__file__).resolve().parent.parent          # backend/
DATA_DIR: Path = BASE_DIR / "data"
SAVED_MODELS_DIR: Path = BASE_DIR / "saved_models"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"

# ── Dataset ───────────────────────────────────────────────────────────────────
DATASET_PATH: Path = DATA_DIR / "german_credit_data.csv"

# ── Reproducibility ───────────────────────────────────────────────────────────
RANDOM_SEED: int = 42

# ── Train / test split ────────────────────────────────────────────────────────
TEST_SIZE: float = 0.20

# ── SMOTE ────────────────────────────────────────────────────────────────────
SMOTE_K_NEIGHBORS: int = 5

# ── Cross-validation ──────────────────────────────────────────────────────────
CV_FOLDS: int = 5

# ── RandomizedSearchCV ────────────────────────────────────────────────────────
RANDOMIZED_SEARCH_ITER: int = 50

# ── Target column ─────────────────────────────────────────────────────────────
TARGET_COLUMN: str = "Risk"

# ── Saved artifact file names ─────────────────────────────────────────────────
BEST_MODEL_PATH: Path = SAVED_MODELS_DIR / "best_model.joblib"
PREPROCESSOR_PIPELINE_PATH: Path = SAVED_MODELS_DIR / "preprocessor_pipeline.joblib"
ENCODER_PATH: Path = SAVED_MODELS_DIR / "encoder.joblib"
SCALER_PATH: Path = SAVED_MODELS_DIR / "scaler.joblib"
FEATURE_NAMES_PATH: Path = SAVED_MODELS_DIR / "feature_names.joblib"
SHAP_EXPLAINER_PATH: Path = SAVED_MODELS_DIR / "shap_explainer.joblib"

# ── Output file names ─────────────────────────────────────────────────────────
METRICS_JSON_PATH: Path = OUTPUTS_DIR / "metrics.json"
CONFUSION_MATRIX_PATH: Path = OUTPUTS_DIR / "confusion_matrix.png"
ROC_CURVE_PATH: Path = OUTPUTS_DIR / "roc_curve.png"
CLASSIFICATION_REPORT_PATH: Path = OUTPUTS_DIR / "classification_report.txt"
SHAP_SUMMARY_PATH: Path = OUTPUTS_DIR / "shap_summary.png"
SHAP_BAR_PATH: Path = OUTPUTS_DIR / "shap_bar.png"
SHAP_WATERFALL_PATH: Path = OUTPUTS_DIR / "shap_waterfall.png"

# ── Ensure output directories exist ──────────────────────────────────────────
SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
