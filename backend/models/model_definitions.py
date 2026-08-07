"""
models/model_definitions.py
-----------------------------
Centralised model configurations and hyperparameter search spaces.

Three models are defined:
1. Logistic Regression     — interpretable baseline.
2. Random Forest           — strong ensemble benchmark.
3. XGBoost                 — primary candidate (best per literature).

The XGBoost hyperparameter search space is designed for ``RandomizedSearchCV``
and covers the most impactful parameters while keeping search efficient.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from utils.config import RANDOM_SEED

# ── Model 1: Logistic Regression ─────────────────────────────────────────────
LOGISTIC_REGRESSION = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",      # Handles residual imbalance after SMOTE
    solver="lbfgs",
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

# ── Model 2: Random Forest ────────────────────────────────────────────────────
RANDOM_FOREST = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

# ── Model 3: XGBoost ──────────────────────────────────────────────────────────
XGBOOST = XGBClassifier(
    eval_metric="logloss",
    random_state=RANDOM_SEED,
    n_jobs=-1,
    verbosity=0,
)

# ── Model registry ────────────────────────────────────────────────────────────
# Used by the trainer to iterate over candidates.
MODEL_REGISTRY: dict[str, object] = {
    "Logistic Regression": LOGISTIC_REGRESSION,
    "Random Forest": RANDOM_FOREST,
    "XGBoost": XGBOOST,
}

# ── XGBoost RandomizedSearchCV parameter distributions ───────────────────────
# Covers the most impactful XGBoost hyperparameters.
# Ranges are informed by the literature review findings.
XGBOOST_PARAM_DIST: dict[str, list | np.ndarray] = {
    "n_estimators": [100, 200, 300, 400, 500],
    "max_depth": [3, 4, 5, 6, 7, 8],
    "learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2, 0.3],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5, 7, 10],
    "gamma": [0, 0.1, 0.2, 0.3, 0.5],
    "reg_alpha": [0, 0.01, 0.1, 0.5, 1.0],        # L1 regularisation
    "reg_lambda": [0.5, 1.0, 1.5, 2.0, 5.0],       # L2 regularisation
    "scale_pos_weight": [1, 2, 3],                  # Additional imbalance handling
}
