"""
training/trainer.py
--------------------
Training orchestration for the Credit Risk Prediction pipeline.

Workflow
--------
1. Stratified train/test split (80/20).
2. Apply SMOTE **only** to the training set (prevents data leakage).
3. Train all three candidate models (LR, RF, XGBoost).
4. Compare by ROC-AUC; select the best-performing model.
5. Tune XGBoost via RandomizedSearchCV (efficient; not exhaustive).
6. Re-evaluate tuned XGBoost; swap in as final model if it beats the
   current best.
7. Return all results for downstream evaluation and artifact saving.

Design decisions
----------------
* SMOTE is applied **after** splitting to avoid leakage of synthetic minority
  samples into the test set — the primary flaw found in the reviewed literature.
* ``RandomizedSearchCV`` is used over ``GridSearchCV`` for efficiency (only
  2.8% of reviewed papers used it, highlighting a gap this project addresses).
* ROC-AUC is the primary selection metric — it is class-distribution agnostic,
  making it robust for imbalanced datasets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from typing import Any, Tuple

from models.model_definitions import (
    MODEL_REGISTRY,
    XGBOOST_PARAM_DIST,
    XGBOOST,
)
from utils.config import (
    CV_FOLDS,
    RANDOM_SEED,
    RANDOMIZED_SEARCH_ITER,
    SMOTE_K_NEIGHBORS,
    TEST_SIZE,
)
from utils.logger import get_logger

logger = get_logger(__name__)


def split_data(
    X: np.ndarray,
    y: pd.Series,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform a stratified train/test split.

    Stratification ensures the class ratio is preserved in both sets, which is
    critical for imbalanced datasets.

    Parameters
    ----------
    X : np.ndarray
        Preprocessed feature matrix.
    y : pd.Series
        Binary target vector.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``(X_train, X_test, y_train, y_test)``
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_SEED,
    )
    logger.info(
        "Train/test split — train: %d, test: %d (stratified)",
        len(X_train),
        len(X_test),
    )
    logger.info(
        "Training class distribution — 0: %d, 1: %d",
        int((y_train == 0).sum()),
        int((y_train == 1).sum()),
    )
    return X_train, X_test, y_train, y_test


def apply_smote(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE oversampling to the training set only.

    SMOTE (Synthetic Minority Oversampling Technique) generates synthetic
    samples for the minority class by interpolating between existing minority
    samples in feature space.

    Parameters
    ----------
    X_train : np.ndarray
        Training feature matrix (imbalanced).
    y_train : np.ndarray
        Training target vector.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        ``(X_resampled, y_resampled)`` — balanced training data.
    """
    logger.info("Applying SMOTE to training data ...")
    smote = SMOTE(k_neighbors=SMOTE_K_NEIGHBORS, random_state=RANDOM_SEED)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    unique, counts = np.unique(y_resampled, return_counts=True)
    dist = dict(zip(unique.tolist(), counts.tolist()))
    logger.info(
        "SMOTE complete — resampled class distribution: %s  (total: %d)",
        dist,
        len(y_resampled),
    )
    return X_resampled, y_resampled


def train_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """
    Train all candidate models and evaluate them by ROC-AUC on the test set.

    A ``StratifiedKFold`` cross-validation is also run on the training set for
    each model to provide a more robust performance estimate.

    Parameters
    ----------
    X_train : np.ndarray
        SMOTE-balanced training features.
    y_train : np.ndarray
        SMOTE-balanced training labels.
    X_test : np.ndarray
        Held-out test features.
    y_test : np.ndarray
        Held-out test labels.

    Returns
    -------
    dict[str, dict[str, Any]]
        Nested dict mapping model name → {``model``, ``test_auc``, ``cv_auc_mean``, ``cv_auc_std``}.
    """
    results: dict[str, dict[str, Any]] = {}
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    logger.info("=" * 60)
    logger.info("Training %d candidate models ...", len(MODEL_REGISTRY))

    for name, model in MODEL_REGISTRY.items():
        logger.info("Training: %s", name)

        # Cross-validation on balanced training data
        cv_scores = cross_val_score(
            model, X_train, y_train, cv=skf, scoring="roc_auc", n_jobs=-1
        )

        # Fit on full training set
        model.fit(X_train, y_train)

        # Test set AUC
        y_proba = model.predict_proba(X_test)[:, 1]
        test_auc = roc_auc_score(y_test, y_proba)

        results[name] = {
            "model": model,
            "test_auc": round(test_auc, 4),
            "cv_auc_mean": round(cv_scores.mean(), 4),
            "cv_auc_std": round(cv_scores.std(), 4),
        }

        logger.info(
            "  %-22s | Test AUC: %.4f | CV AUC: %.4f ± %.4f",
            name,
            test_auc,
            cv_scores.mean(),
            cv_scores.std(),
        )

    logger.info("=" * 60)
    return results


def select_best_model(
    results: dict[str, dict[str, Any]],
) -> Tuple[str, Any, float]:
    """
    Identify the model with the highest test ROC-AUC.

    Parameters
    ----------
    results : dict[str, dict[str, Any]]
        Output of ``train_all_models()``.

    Returns
    -------
    Tuple[str, Any, float]
        ``(best_name, best_model, best_auc)``
    """
    best_name = max(results, key=lambda k: results[k]["test_auc"])
    best_model = results[best_name]["model"]
    best_auc = results[best_name]["test_auc"]

    logger.info(
        "Best model selected: '%s' with Test AUC = %.4f", best_name, best_auc
    )
    return best_name, best_model, best_auc


def tune_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> Tuple[XGBClassifier, float, dict[str, Any]]:
    """
    Optimise XGBoost hyperparameters using ``RandomizedSearchCV``.

    Uses ``StratifiedKFold`` CV internally, scoring on ROC-AUC.
    RandomizedSearchCV samples ``RANDOMIZED_SEARCH_ITER`` parameter
    combinations from ``XGBOOST_PARAM_DIST``, which is far more efficient
    than exhaustive grid search.

    Parameters
    ----------
    X_train : np.ndarray
        SMOTE-balanced training features.
    y_train : np.ndarray
        SMOTE-balanced training labels.

    Returns
    -------
    Tuple[XGBClassifier, float, dict[str, Any]]
        ``(best_estimator, best_cv_score, best_params)``
    """
    logger.info("Starting XGBoost hyperparameter tuning (RandomizedSearchCV) ...")
    logger.info(
        "Search space: %d iterations, %d-fold CV", RANDOMIZED_SEARCH_ITER, CV_FOLDS
    )

    base_xgb = XGBClassifier(
        eval_metric="logloss",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbosity=0,
    )

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    search = RandomizedSearchCV(
        estimator=base_xgb,
        param_distributions=XGBOOST_PARAM_DIST,
        n_iter=RANDOMIZED_SEARCH_ITER,
        scoring="roc_auc",
        cv=skf,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )

    search.fit(X_train, y_train)

    best_estimator: XGBClassifier = search.best_estimator_
    best_score: float = round(search.best_score_, 4)
    best_params: dict[str, Any] = search.best_params_

    logger.info("Tuning complete — best CV AUC: %.4f", best_score)
    logger.info("Best parameters: %s", best_params)

    return best_estimator, best_score, best_params


def run_training(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """
    Full training orchestration entry point.

    Receives pre-split, pre-processed data so that the preprocessing
    pipeline is fitted exclusively on training rows in the caller
    (main.py), eliminating preprocessing data leakage.

    Executes: SMOTE → train all → select best → tune XGBoost →
    compare tuned vs. best → return final model and all metadata.

    Parameters
    ----------
    X_train : np.ndarray
        Preprocessed training feature matrix (fitted on training rows only).
    X_test : np.ndarray
        Preprocessed test feature matrix (transformed, never fitted on).
    y_train : np.ndarray
        Binary-encoded training labels.
    y_test : np.ndarray
        Binary-encoded test labels.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - ``final_model``      : trained estimator (best overall)
        - ``final_model_name`` : display name of the final model
        - ``X_train``          : pre-SMOTE training features
        - ``X_test``           : test features
        - ``y_train``          : training labels
        - ``y_test``           : test labels
        - ``X_train_smote``    : SMOTE-balanced training features
        - ``y_train_smote``    : SMOTE-balanced training labels
        - ``model_results``    : all-model comparison dict
        - ``tuned_xgb``        : tuned XGBoost estimator
        - ``tuned_xgb_params`` : best hyperparameters
        - ``tuned_xgb_cv_auc`` : CV AUC of tuned XGBoost
    """
    # 1. SMOTE on training only (split already performed in main.py)
    X_train_smote, y_train_smote = apply_smote(X_train, y_train)

    # 3. Train and compare all models
    model_results = train_all_models(X_train_smote, y_train_smote, X_test, y_test)

    # 4. Select best baseline model
    best_name, best_model, best_auc = select_best_model(model_results)

    # 5. Tune XGBoost
    tuned_xgb, tuned_cv_auc, best_params = tune_xgboost(X_train_smote, y_train_smote)

    # 6. Evaluate tuned XGBoost on test set
    y_proba_tuned = tuned_xgb.predict_proba(X_test)[:, 1]
    tuned_test_auc = round(roc_auc_score(y_test, y_proba_tuned), 4)
    logger.info("Tuned XGBoost Test AUC: %.4f", tuned_test_auc)

    # 7. Final model decision
    if tuned_test_auc >= best_auc:
        final_model = tuned_xgb
        final_model_name = "XGBoost (Tuned)"
        logger.info(
            "Final model: XGBoost (Tuned) [AUC: %.4f ≥ %.4f]",
            tuned_test_auc,
            best_auc,
        )
    else:
        final_model = best_model
        final_model_name = best_name
        logger.info(
            "Final model: %s [AUC: %.4f retained over tuned XGBoost AUC: %.4f]",
            best_name,
            best_auc,
            tuned_test_auc,
        )

    return {
        "final_model": final_model,
        "final_model_name": final_model_name,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_smote": X_train_smote,
        "y_train_smote": y_train_smote,
        "model_results": model_results,
        "tuned_xgb": tuned_xgb,
        "tuned_xgb_params": best_params,
        "tuned_xgb_cv_auc": tuned_cv_auc,
        "tuned_xgb_test_auc": tuned_test_auc,
    }
