"""
explainability/shap_explainer.py
---------------------------------
SHAP (SHapley Additive exPlanations) integration for the Credit Risk
Prediction pipeline.

This module addresses a key limitation of the reviewed literature: only 18 of
67 papers implemented any form of explainability, and most used black-box models
without transparency.

Explanations generated
-----------------------
* **Global Feature Importance** — mean absolute SHAP values across all test samples.
* **Summary Plot** (beeswarm) — shows the impact of each feature per sample.
* **Bar Plot** — ranked mean |SHAP| values; clean global importance chart.
* **Waterfall Plot** — single-instance decomposition (first test sample).
* **SHAP Explainer object** — persisted to disk for reuse in inference/frontend.

Implementation notes
--------------------
* ``shap.TreeExplainer`` is used directly with the trained XGBoost model for
  efficient exact Shapley value computation (no approximation needed for tree models).
* All plots use a non-interactive Matplotlib backend.
* Feature names are injected to make plots interpretable.
"""

from __future__ import annotations

import warnings
from typing import Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import shap

from utils.config import (
    SHAP_BAR_PATH,
    SHAP_EXPLAINER_PATH,
    SHAP_SUMMARY_PATH,
    SHAP_WATERFALL_PATH,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# Silence verbose SHAP deprecation warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# ── Plot aesthetics ───────────────────────────────────────────────────────────
BACKGROUND_COLOR = "#0F172A"
SURFACE_COLOR = "#1E293B"
TEXT_COLOR = "#F8FAFC"
SECONDARY_TEXT_COLOR = "#94A3B8"

plt.rcParams.update(
    {
        "figure.facecolor": BACKGROUND_COLOR,
        "axes.facecolor": SURFACE_COLOR,
        "axes.edgecolor": (1.0, 1.0, 1.0, 0.15),
        "axes.labelcolor": TEXT_COLOR,
        "xtick.color": SECONDARY_TEXT_COLOR,
        "ytick.color": SECONDARY_TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": BACKGROUND_COLOR,
    }
)


def build_explainer(model: Any) -> shap.TreeExplainer:
    """
    Create a SHAP ``TreeExplainer`` for the trained XGBoost model.

    ``TreeExplainer`` computes exact Shapley values in polynomial time using
    the tree structure, making it both fast and exact for gradient boosting models.

    Parameters
    ----------
    model : Any
        Trained XGBoost (or other tree-based) sklearn-compatible estimator.

    Returns
    -------
    shap.TreeExplainer
        Fitted SHAP explainer.
    """
    logger.info("Building SHAP TreeExplainer ...")
    explainer = shap.TreeExplainer(model)
    logger.info("SHAP explainer built successfully.")
    return explainer


def compute_shap_values(
    explainer: shap.TreeExplainer,
    X_test: np.ndarray,
    feature_names: list[str],
) -> shap.Explanation:
    """
    Compute SHAP values for the test set.

    Returns a ``shap.Explanation`` object that wraps raw SHAP values with
    feature names and base values — compatible with all SHAP plotting functions.

    Parameters
    ----------
    explainer : shap.TreeExplainer
        Fitted SHAP explainer.
    X_test : np.ndarray
        Test feature matrix (preprocessed, same shape as training).
    feature_names : list[str]
        Ordered list of feature names matching ``X_test`` columns.

    Returns
    -------
    shap.Explanation
        SHAP explanation object for the positive class (class 1 = High Risk).
    """
    logger.info("Computing SHAP values for %d test samples ...", len(X_test))
    shap_values = explainer(X_test)

    # For binary classification, TreeExplainer returns shape (n, features, 2)
    # We want class 1 (High Risk) explanations
    if len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, 1]

    # Inject feature names
    shap_values.feature_names = feature_names

    logger.info("SHAP values computed — shape: %s", shap_values.values.shape)
    return shap_values


def get_global_feature_importance(
    shap_values: shap.Explanation,
    feature_names: list[str],
    top_n: int = 15,
) -> dict[str, float]:
    """
    Compute global feature importance as mean absolute SHAP values.

    Parameters
    ----------
    shap_values : shap.Explanation
        SHAP explanation object.
    feature_names : list[str]
        Feature names corresponding to SHAP value columns.
    top_n : int
        Number of top features to include in the returned dict (default 15).

    Returns
    -------
    dict[str, float]
        Mapping of feature name -> mean |SHAP| value, sorted descending.
    """
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    importance_dict = dict(zip(feature_names, mean_abs_shap.tolist()))
    sorted_importance = dict(
        sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:top_n]
    )

    logger.info("Top %d features by mean |SHAP|:", top_n)
    for feat, val in sorted_importance.items():
        logger.info("  %-35s : %.5f", feat, val)

    return sorted_importance


def plot_summary(
    shap_values: shap.Explanation,
    X_test: np.ndarray,
    feature_names: list[str],
) -> None:
    """
    Generate and save a SHAP beeswarm summary plot.
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    shap.summary_plot(
        shap_values.values,
        X_test,
        feature_names=feature_names,
        show=False,
        plot_type="dot",
        max_display=20,
        color_bar=True,
    )
    
    # Stylize axes & labels
    ax = plt.gca()
    ax.xaxis.label.set_color(SECONDARY_TEXT_COLOR)
    ax.xaxis.label.set_fontsize(15)
    ax.yaxis.label.set_color(SECONDARY_TEXT_COLOR)
    ax.yaxis.label.set_fontsize(15)
    ax.tick_params(axis='x', colors=SECONDARY_TEXT_COLOR, labelsize=13)
    ax.tick_params(axis='y', colors="#F8FAFC", labelsize=13)  # Make feature names size 13 and bright white

    # Grid lines
    ax.grid(True, linestyle="--", alpha=0.08, color="#FFFFFF")

    # Spines
    for spine in ax.spines.values():
        spine.set_color((1.0, 1.0, 1.0, 0.15))

    # Stylize colorbar text if present
    for a in fig.axes:
        if a != ax:
            a.tick_params(labelsize=13, colors=SECONDARY_TEXT_COLOR)
            a.yaxis.label.set_color(SECONDARY_TEXT_COLOR)
            a.yaxis.label.set_fontsize(13)

    plt.title(
        "SHAP Summary Plot — Global Feature Impact (High Risk Class)",
        fontsize=20,
        fontweight="bold",
        pad=15,
        color=TEXT_COLOR,
    )
    plt.tight_layout()
    plt.savefig(SHAP_SUMMARY_PATH, facecolor=BACKGROUND_COLOR, bbox_inches="tight", dpi=300)
    plt.close(fig)
    logger.info("SHAP summary plot saved -> %s", SHAP_SUMMARY_PATH)


def plot_bar(
    shap_values: shap.Explanation,
    feature_names: list[str],
) -> None:
    """
    Generate and save a SHAP bar plot of mean absolute SHAP values.
    """
    fig, ax = plt.subplots(figsize=(11, 7))
    shap.summary_plot(
        shap_values.values,
        feature_names=feature_names,
        show=False,
        plot_type="bar",
        max_display=20,
    )
    
    # Stylize axes & labels
    ax = plt.gca()
    ax.xaxis.label.set_color(SECONDARY_TEXT_COLOR)
    ax.xaxis.label.set_fontsize(15)
    ax.yaxis.label.set_color(SECONDARY_TEXT_COLOR)
    ax.yaxis.label.set_fontsize(15)
    ax.tick_params(axis='x', colors=SECONDARY_TEXT_COLOR, labelsize=13)
    ax.tick_params(axis='y', colors="#F8FAFC", labelsize=13)  # Make feature names size 13 and bright white

    # Grid lines
    ax.grid(True, linestyle="--", alpha=0.08, color="#FFFFFF")

    # Spines
    for spine in ax.spines.values():
        spine.set_color((1.0, 1.0, 1.0, 0.15))

    plt.title(
        "SHAP Feature Importance — Mean |SHAP Value|",
        fontsize=20,
        fontweight="bold",
        pad=15,
        color=TEXT_COLOR,
    )
    plt.tight_layout()
    plt.savefig(SHAP_BAR_PATH, facecolor=BACKGROUND_COLOR, bbox_inches="tight", dpi=300)
    plt.close(fig)
    logger.info("SHAP bar plot saved -> %s", SHAP_BAR_PATH)


def plot_waterfall(
    explainer: shap.TreeExplainer,
    X_test: np.ndarray,
    feature_names: list[str],
    sample_index: int = 0,
) -> None:
    """
    Generate and save a SHAP waterfall plot for a single prediction.
    """
    shap_values_single = explainer(X_test[sample_index : sample_index + 1])

    # For binary classification get class 1
    if len(shap_values_single.shape) == 3:
        shap_values_single = shap_values_single[:, :, 1]

    shap_values_single.feature_names = feature_names

    fig, ax = plt.subplots(figsize=(12, 8))
    shap.waterfall_plot(
        shap_values_single[0],
        show=False,
        max_display=20,
    )
    
    # Stylize axes & labels
    ax = plt.gca()
    ax.xaxis.label.set_color(SECONDARY_TEXT_COLOR)
    ax.xaxis.label.set_fontsize(15)
    ax.yaxis.label.set_color(SECONDARY_TEXT_COLOR)
    ax.yaxis.label.set_fontsize(15)
    ax.tick_params(axis='x', colors=SECONDARY_TEXT_COLOR, labelsize=13)
    ax.tick_params(axis='y', colors="#F8FAFC", labelsize=13)  # Make feature names size 13 and bright white

    # Stylize waterfall text labels to white
    for text in ax.texts:
        text.set_color(TEXT_COLOR)
        text.set_fontsize(13)

    # Spines
    for spine in ax.spines.values():
        spine.set_color((1.0, 1.0, 1.0, 0.15))

    plt.title(
        f"Prediction Explanation — Individual Feature Attribution",
        fontsize=20,
        fontweight="bold",
        pad=15,
        color=TEXT_COLOR,
    )
    plt.tight_layout()
    plt.savefig(SHAP_WATERFALL_PATH, facecolor=BACKGROUND_COLOR, bbox_inches="tight", dpi=300)
    plt.close(fig)
    logger.info("SHAP waterfall plot saved -> %s", SHAP_WATERFALL_PATH)


def run_shap_analysis(
    model: Any,
    X_test: np.ndarray,
    feature_names: list[str],
) -> tuple[shap.TreeExplainer, shap.Explanation, dict[str, float]]:
    """
    Full SHAP analysis orchestration entry point.

    Builds the explainer, computes SHAP values, generates all plots, and
    returns the explainer + explanation objects for artifact persistence.

    Parameters
    ----------
    model : Any
        Trained XGBoost (or tree-based) estimator.
    X_test : np.ndarray
        Test feature matrix.
    feature_names : list[str]
        Feature names matching columns in ``X_test``.

    Returns
    -------
    tuple[shap.TreeExplainer, shap.Explanation, dict[str, float]]
        ``(explainer, shap_values, global_importance)``
    """
    logger.info("Starting SHAP analysis ...")

    # 1. Build explainer
    explainer = build_explainer(model)

    # 2. Compute values
    shap_values = compute_shap_values(explainer, X_test, feature_names)

    # 3. Global importance
    global_importance = get_global_feature_importance(shap_values, feature_names)

    # 4. Plots
    plot_summary(shap_values, X_test, feature_names)
    plot_bar(shap_values, feature_names)
    plot_waterfall(explainer, X_test, feature_names, sample_index=0)

    logger.info("SHAP analysis complete — all plots saved.")
    return explainer, shap_values, global_importance
