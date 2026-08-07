"""
main.py
--------
Master orchestrator for the Explainable Credit Risk Prediction Pipeline.

Execution order
---------------
1.  Load & preprocess the German Credit Risk Dataset.
2.  Apply feature engineering (5 domain-driven features).
3.  Rebuild the preprocessing pipeline to include engineered features.
4.  Train/test split -> SMOTE on training data.
5.  Train Logistic Regression, Random Forest, and XGBoost.
6.  Select best model by ROC-AUC.
7.  Tune XGBoost via RandomizedSearchCV.
8.  Evaluate the final model (metrics + confusion matrix + ROC curve).
9.  Run SHAP analysis (summary + bar + waterfall plots).
10. Save all artifacts (model, pipeline, encoder, scaler, feature names,
    SHAP explainer) using joblib.

Usage
-----
    python main.py

All outputs are written to:
    backend/outputs/       — plots, metrics JSON, classification report, log
    backend/saved_models/  — joblib artifacts
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ── Ensure backend/ is on the Python path when run from any working directory ─
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# ── Project imports ────────────────────────────────────────────────────────────
from utils.config import (
    BEST_MODEL_PATH,
    ENCODER_PATH,
    FEATURE_NAMES_PATH,
    PREPROCESSOR_PIPELINE_PATH,
    RANDOM_SEED,
    SCALER_PATH,
    SHAP_EXPLAINER_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
)
from utils.logger import get_logger

from preprocessing.preprocessor import (
    build_preprocessing_pipeline,
    detect_and_report_missing,
    encode_binary_sex,
    get_feature_names_after_pipeline,
    load_data,
    remove_duplicates,
)
from feature_engineering.feature_engineer import apply_all_features
from training.trainer import run_training
from evaluation.evaluator import run_evaluation
from explainability.shap_explainer import run_shap_analysis

logger = get_logger("main")


def save_artifacts(
    model: object,
    pipeline: Pipeline,
    col_transformer: ColumnTransformer,
    scaler: StandardScaler,
    feature_names: list[str],
    shap_explainer: object,
) -> None:
    """
    Persist all pipeline artifacts using joblib.

    Artifacts saved
    ---------------
    * best_model.joblib           — final trained estimator
    * preprocessor_pipeline.joblib — full sklearn Pipeline
    * encoder.joblib              — ColumnTransformer (holds all encoders)
    * scaler.joblib               — StandardScaler (extracted from pipeline)
    * feature_names.joblib        — ordered list of feature column names
    * shap_explainer.joblib       — SHAP TreeExplainer object

    Parameters
    ----------
    model : object
        Final trained estimator.
    pipeline : Pipeline
        Fitted sklearn preprocessing Pipeline.
    col_transformer : ColumnTransformer
        Fitted inner ColumnTransformer (contains encoders + scalers).
    scaler : StandardScaler
        Scaler step extracted from the numeric sub-pipeline.
    feature_names : list[str]
        Ordered feature names after pipeline transformation.
    shap_explainer : object
        Fitted shap.TreeExplainer instance.
    """
    logger.info("Saving artifacts to saved_models/ ...")

    joblib.dump(model, BEST_MODEL_PATH)
    logger.info("  [OK] best_model.joblib")

    joblib.dump(pipeline, PREPROCESSOR_PIPELINE_PATH)
    logger.info("  [OK] preprocessor_pipeline.joblib")

    joblib.dump(col_transformer, ENCODER_PATH)
    logger.info("  [OK] encoder.joblib")

    joblib.dump(scaler, SCALER_PATH)
    logger.info("  [OK] scaler.joblib")

    joblib.dump(feature_names, FEATURE_NAMES_PATH)
    logger.info("  [OK] feature_names.joblib")

    joblib.dump(shap_explainer, SHAP_EXPLAINER_PATH)
    logger.info("  [OK] shap_explainer.joblib")

    logger.info("All 6 artifacts saved successfully.")


def main() -> None:
    """
    Run the complete credit risk prediction pipeline end-to-end.
    """
    start_time = time.time()

    logger.info("+======================================================+")
    logger.info("|   Explainable Credit Risk Prediction Pipeline        |")
    logger.info("|   German Credit Dataset — Backend ML System          |")
    logger.info("+======================================================+")

    # ── STEP 1: Load raw data ─────────────────────────────────────────────────
    logger.info("\n[STEP 1/10] Loading dataset ...")
    df = load_data()

    # ── STEP 2: Detect missing & remove duplicates ────────────────────────────
    logger.info("\n[STEP 2/10] Cleaning data ...")
    detect_and_report_missing(df)
    df = remove_duplicates(df)

    # ── STEP 3: Separate target & binary-encode Sex ───────────────────────────
    logger.info("\n[STEP 3/10] Separating target and encoding Sex ...")
    y = df[TARGET_COLUMN].map({"good": 0, "bad": 1})
    X_raw = df.drop(columns=[TARGET_COLUMN]).copy()
    X_raw = encode_binary_sex(X_raw)

    logger.info(
        "Class distribution — Low Risk (0): %d | High Risk (1): %d",
        int((y == 0).sum()),
        int((y == 1).sum()),
    )

    # ── STEP 4: Feature engineering ──────────────────────────────────────────
    logger.info("\n[STEP 4/10] Applying feature engineering ...")
    X_engineered = apply_all_features(X_raw)
    logger.info("Feature matrix shape after engineering: %s", X_engineered.shape)

    # ── STEP 5: Build & fit preprocessing pipeline ───────────────────────────
    logger.info("\n[STEP 5/10] Building and fitting preprocessing pipeline ...")

    # Rebuild pipeline to accommodate engineered numeric columns
    from preprocessing.preprocessor import (
        NUMERIC_COLS,
        ORDINAL_SAVING_COL,
        ORDINAL_CHECKING_COL,
        OHE_COLS,
        BINARY_COL,
        SAVING_ORDER,
        CHECKING_ORDER,
    )
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder

    # Engineered features are all numeric
    ENGINEERED_NUMERIC = [
        "loan_duration_ratio",
        "age_group",
        "employment_stability",
        "savings_checking_score",
        "housing_risk_score",
    ]
    ALL_NUMERIC = NUMERIC_COLS + ENGINEERED_NUMERIC

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    ordinal_saving_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[SAVING_ORDER],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])
    ordinal_checking_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[CHECKING_ORDER],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])
    ohe_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            drop="first",
        )),
    ])
    binary_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    col_transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, ALL_NUMERIC),
            ("ordinal_saving", ordinal_saving_pipeline, ORDINAL_SAVING_COL),
            ("ordinal_checking", ordinal_checking_pipeline, ORDINAL_CHECKING_COL),
            ("ohe", ohe_pipeline, OHE_COLS),
            ("binary", binary_pipeline, [BINARY_COL]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    pipeline = Pipeline([("col_transformer", col_transformer)])

    # ── Split BEFORE fitting the pipeline — prevents preprocessing leakage ─────
    # The pipeline must learn only from training-set statistics (mean, std, etc.).
    # Test rows must never influence the fitted transformers.
    X_train_raw, X_test_raw, y_train_split, y_test_split = train_test_split(
        X_engineered,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_SEED,
    )
    logger.info(
        "Pre-split — train: %d rows | test: %d rows (stratified, seed=%d)",
        len(X_train_raw),
        len(X_test_raw),
        RANDOM_SEED,
    )

    # Fit on X_train ONLY, then transform each set independently
    X_train_processed = pipeline.fit_transform(X_train_raw)
    X_test_processed = pipeline.transform(X_test_raw)

    feature_names = get_feature_names_after_pipeline(col_transformer)

    # Extract the scaler for artifact persistence
    scaler: StandardScaler = (
        col_transformer
        .named_transformers_["numeric"]
        .named_steps["scaler"]
    )

    logger.info(
        "Preprocessing complete — X_train: %s | X_test: %s | features: %d",
        X_train_processed.shape,
        X_test_processed.shape,
        len(feature_names),
    )
    logger.info("Feature names: %s", feature_names)

    # ── STEP 6: Training ──────────────────────────────────────────────────────
    logger.info("\n[STEP 6/10] Training models ...")
    training_results = run_training(
        X_train_processed, X_test_processed, y_train_split, y_test_split
    )

    final_model = training_results["final_model"]
    final_model_name = training_results["final_model_name"]
    X_test = training_results["X_test"]
    y_test = training_results["y_test"]
    X_train_smote = training_results["X_train_smote"]
    y_train_smote = training_results["y_train_smote"]

    logger.info("\nModel comparison summary:")
    for name, res in training_results["model_results"].items():
        logger.info(
            "  %-22s | Test AUC: %.4f | CV AUC: %.4f ± %.4f",
            name,
            res["test_auc"],
            res["cv_auc_mean"],
            res["cv_auc_std"],
        )

    logger.info("\nTuned XGBoost -> CV AUC: %.4f | Test AUC: %.4f",
        training_results["tuned_xgb_cv_auc"],
        training_results["tuned_xgb_test_auc"],
    )
    logger.info("Final model selected: %s", final_model_name)

    # ── STEP 7: Evaluation ────────────────────────────────────────────────────
    logger.info("\n[STEP 7/10] Evaluating final model ...")
    metrics = run_evaluation(final_model, final_model_name, X_test, y_test)

    # ── STEP 8: SHAP analysis ──────────────────────────────────────────────────
    logger.info("\n[STEP 8/10] Running SHAP explainability analysis ...")

    # SHAP requires an XGBoost model; if the final model is not XGBoost,
    # use the tuned XGBoost for explainability (best for SHAP TreeExplainer).
    from xgboost import XGBClassifier
    if isinstance(final_model, XGBClassifier):
        shap_model = final_model
    else:
        logger.info(
            "Final model is not XGBoost — using tuned XGBoost for SHAP analysis."
        )
        shap_model = training_results["tuned_xgb"]
        # Ensure tuned XGBoost is fitted on SMOTE data
        shap_model.fit(X_train_smote, y_train_smote)

    explainer, shap_values, global_importance = run_shap_analysis(
        shap_model, X_test, feature_names
    )

    # ── STEP 9: Save all artifacts ─────────────────────────────────────────────
    logger.info("\n[STEP 9/10] Saving all artifacts ...")
    save_artifacts(
        model=final_model,
        pipeline=pipeline,
        col_transformer=col_transformer,
        scaler=scaler,
        feature_names=feature_names,
        shap_explainer=explainer,
    )

    # ── STEP 10: Final summary ─────────────────────────────────────────────────
    elapsed = time.time() - start_time
    logger.info("\n[STEP 10/10] Pipeline complete.")
    logger.info("=" * 60)
    logger.info("  Final Model         : %s", final_model_name)
    logger.info("  Accuracy            : %.4f", metrics["accuracy"])
    logger.info("  Precision           : %.4f", metrics["precision"])
    logger.info("  Recall              : %.4f", metrics["recall"])
    logger.info("  F1 Score            : %.4f", metrics["f1_score"])
    logger.info("  ROC-AUC             : %.4f", metrics["roc_auc"])
    logger.info("  Elapsed Time        : %.1f seconds", elapsed)
    logger.info("=" * 60)
    logger.info("\nOutputs written to:")
    logger.info("  outputs/confusion_matrix.png")
    logger.info("  outputs/roc_curve.png")
    logger.info("  outputs/classification_report.txt")
    logger.info("  outputs/metrics.json")
    logger.info("  outputs/shap_summary.png")
    logger.info("  outputs/shap_bar.png")
    logger.info("  outputs/shap_waterfall.png")
    logger.info("  outputs/pipeline.log")
    logger.info("")
    logger.info("Saved models written to:")
    logger.info("  saved_models/best_model.joblib")
    logger.info("  saved_models/preprocessor_pipeline.joblib")
    logger.info("  saved_models/encoder.joblib")
    logger.info("  saved_models/scaler.joblib")
    logger.info("  saved_models/feature_names.joblib")
    logger.info("  saved_models/shap_explainer.joblib")


if __name__ == "__main__":
    main()
