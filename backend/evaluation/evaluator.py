"""
evaluation/evaluator.py
------------------------
Comprehensive model evaluation for the Credit Risk Prediction pipeline.

Metrics computed
----------------
* Accuracy
* Precision (weighted)
* Recall (weighted)
* F1 Score (weighted)
* ROC-AUC

Artefacts generated (saved to outputs/)
----------------------------------------
* Confusion matrix plot (PNG)
* ROC curve plot (PNG)
* Classification report (TXT)
* Metrics summary (JSON)

All plots are saved using a non-interactive Matplotlib backend to avoid
GUI dependency on headless or server environments.
"""

from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — no display required

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from utils.config import (
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    METRICS_JSON_PATH,
    ROC_CURVE_PATH,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Plot aesthetics ───────────────────────────────────────────────────────────
PALETTE = {
    "primary": "#3B82F6",
    "secondary": "#EF4444",
    "background": "#0F172A",
    "surface": "#1E293B",
    "text": "#F8FAFC",
    "secondary_text": "#94A3B8",
    "green": "#22C55E",
}

plt.rcParams.update(
    {
        "figure.facecolor": PALETTE["background"],
        "axes.facecolor": PALETTE["surface"],
        "axes.edgecolor": (1.0, 1.0, 1.0, 0.15),
        "axes.labelcolor": PALETTE["text"],
        "xtick.color": PALETTE["secondary_text"],
        "ytick.color": PALETTE["secondary_text"],
        "text.color": PALETTE["text"],
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": PALETTE["background"],
    }
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    model_name: str,
) -> dict[str, Any]:
    """
    Compute all classification metrics and log them.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth binary labels.
    y_pred : np.ndarray
        Predicted binary labels.
    y_proba : np.ndarray
        Predicted probabilities for the positive class (class 1).
    model_name : str
        Display name of the evaluated model.

    Returns
    -------
    dict[str, Any]
        Dictionary of metric names to their values.
    """
    metrics = {
        "model": model_name,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(
            precision_score(y_true, y_pred, zero_division=0, average="weighted"), 4
        ),
        "recall": round(
            recall_score(y_true, y_pred, zero_division=0, average="weighted"), 4
        ),
        "f1_score": round(
            f1_score(y_true, y_pred, zero_division=0, average="weighted"), 4
        ),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
    }

    logger.info("=" * 55)
    logger.info("Evaluation Results — %s", model_name)
    logger.info("=" * 55)
    for key, value in metrics.items():
        if key != "model":
            logger.info("  %-15s : %s", key.upper(), value)
    logger.info("=" * 55)

    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
) -> None:
    """
    Generate and save a styled confusion matrix plot.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low Risk (0)", "High Risk (1)"],
        yticklabels=["Low Risk (0)", "High Risk (1)"],
        linewidths=0.5,
        linecolor=PALETTE["surface"],
        ax=ax,
        annot_kws={"size": 14, "weight": "bold"},
    )

    ax.set_xlabel("Predicted Label", fontsize=15, labelpad=10, color=PALETTE["text"])
    ax.set_ylabel("True Label", fontsize=15, labelpad=10, color=PALETTE["text"])
    ax.tick_params(axis='x', colors=PALETTE["secondary_text"], labelsize=13)
    ax.tick_params(axis='y', colors=PALETTE["secondary_text"], labelsize=13)

    # Style colorbar ticks
    cbar = ax.collections[0].colorbar
    if cbar:
        cbar.ax.tick_params(labelsize=13, colors=PALETTE["secondary_text"])

    ax.set_title(
        f"Confusion Matrix — {model_name}",
        fontsize=20,
        fontweight="bold",
        pad=15,
        color=PALETTE["text"],
    )

    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, facecolor=PALETTE["background"], bbox_inches="tight", dpi=300)
    plt.close(fig)
    logger.info("Confusion matrix saved -> %s", CONFUSION_MATRIX_PATH)


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str,
) -> None:
    """
    Generate and save a styled ROC curve plot.
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc_score = roc_auc_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(
        fpr,
        tpr,
        color=PALETTE["primary"],
        lw=3.0,
        label=f"{model_name} (AUC = {auc_score:.4f})",
    )
    ax.plot(
        [0, 1],
        [0, 1],
        color=PALETTE["secondary"],
        lw=1.5,
        linestyle="--",
        label="Random Classifier",
    )
    ax.fill_between(fpr, tpr, alpha=0.12, color=PALETTE["primary"])

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=15, color=PALETTE["text"])
    ax.set_ylabel("True Positive Rate", fontsize=15, color=PALETTE["text"])
    
    ax.tick_params(axis='x', colors=PALETTE["secondary_text"], labelsize=13)
    ax.tick_params(axis='y', colors=PALETTE["secondary_text"], labelsize=13)

    ax.set_title(
        "ROC Curve — Credit Risk Prediction",
        fontsize=20,
        fontweight="bold",
        pad=15,
        color=PALETTE["text"],
    )
    ax.legend(loc="lower right", fontsize=12, frameon=False)
    ax.grid(True, linestyle="--", alpha=0.08, color="#FFFFFF")

    plt.tight_layout()
    plt.savefig(ROC_CURVE_PATH, facecolor=PALETTE["background"], bbox_inches="tight", dpi=300)
    plt.close(fig)
    logger.info("ROC curve saved -> %s", ROC_CURVE_PATH)


def save_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
) -> str:
    """
    Generate and save the full classification report as a text file.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth labels.
    y_pred : np.ndarray
        Predicted labels.
    model_name : str
        Model name included in the header.

    Returns
    -------
    str
        The classification report string.
    """
    report = classification_report(
        y_true,
        y_pred,
        target_names=["Low Risk (0)", "High Risk (1)"],
        zero_division=0,
    )
    header = (
        f"Classification Report — {model_name}\n"
        f"{'=' * 55}\n"
    )
    full_report = header + report

    with open(CLASSIFICATION_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(full_report)

    logger.info("Classification report saved -> %s", CLASSIFICATION_REPORT_PATH)
    logger.info("\n%s", full_report)
    return full_report


def save_metrics_json(metrics: dict[str, Any]) -> None:
    """
    Persist the metrics dictionary as a JSON file.

    Parameters
    ----------
    metrics : dict[str, Any]
        Dictionary of metric names to values (output of ``compute_metrics``).
    """
    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    logger.info("Metrics JSON saved -> %s", METRICS_JSON_PATH)


def run_evaluation(
    model: Any,
    model_name: str,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """
    Full evaluation orchestration entry point.

    Runs predictions, computes all metrics, generates all plots,
    saves the classification report, and persists the metrics JSON.

    Parameters
    ----------
    model : Any
        Trained sklearn-compatible estimator with ``predict`` and
        ``predict_proba`` methods.
    model_name : str
        Human-readable model name for titles and logs.
    X_test : np.ndarray
        Held-out test feature matrix.
    y_test : np.ndarray
        Held-out test labels.

    Returns
    -------
    dict[str, Any]
        Metrics dictionary (also saved to disk as JSON).
    """
    logger.info("Running evaluation for: %s", model_name)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Compute metrics
    metrics = compute_metrics(y_test, y_pred, y_proba, model_name)

    # Generate plots
    plot_confusion_matrix(y_test, y_pred, model_name)
    plot_roc_curve(y_test, y_proba, model_name)

    # Save classification report
    save_classification_report(y_test, y_pred, model_name)

    # Persist metrics
    save_metrics_json(metrics)

    logger.info("Evaluation complete — all artefacts saved to outputs/")
    return metrics
