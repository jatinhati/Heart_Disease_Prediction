# =============================================================================
# Model Evaluation Module
# =============================================================================
# Comprehensive evaluation of trained models using healthcare-relevant metrics.
#
# WHY these metrics?
#   - Accuracy: overall correctness (misleading if classes are imbalanced).
#   - Precision: Of the positive predictions, how many are correct?
#     Important when false positive costs are high.
#   - Recall: Of actual positive cases, how many did we catch?
#     CRITICAL in medical diagnosis — missing a sick patient (false negative)
#     can be life-threatening. High recall = fewer missed diagnoses.
#   - F1-Score: Harmonic mean of precision & recall. Balances both.
#   - ROC-AUC: Measures discriminative ability across all thresholds.
#     A model that just guesses randomly gets 0.5; perfect = 1.0.
#
# WHY Recall is the most important metric in medical diagnosis:
#   - In heart disease screening, a false negative means telling a sick patient
#     they are healthy. They won't seek treatment, and their condition worsens.
#   - A false positive can be caught by follow-up tests at low cost.
#   - Therefore, minimizing FN >> minimizing FP.
#   - Our primary optimization metric during model selection should be RECALL
#     while maintaining reasonable precision.

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

from training.config import REPORTS_DIR, EDA_DPI

logger = logging.getLogger(__name__)

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-Score",
    "roc_auc": "ROC-AUC",
}


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model",
) -> Dict[str, float]:
    """Compute all evaluation metrics for a single model.

    Args:
        model: Trained classifier with .predict() and .predict_proba().
        X_test: Test feature matrix.
        y_test: Test target vector.
        model_name: Human-readable model name (for logging).

    Returns:
        Dictionary of metric_name -> score.
    """
    logger.info("Evaluating: %s", model_name)

    y_pred = model.predict(X_test)

    # ROC-AUC requires probabilities
    try:
        y_proba = model.predict_proba(X_test)[:, 1]
    except (AttributeError, NotImplementedError):
        y_proba = y_pred  # Fallback for models without predict_proba

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    logger.info(
        "%s — Acc: %.4f, Prec: %.4f, Rec: %.4f, F1: %.4f, AUC: %.4f",
        model_name,
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
        metrics["roc_auc"],
    )

    return metrics


def evaluate_all_models(
    models: Dict[str, object],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Dict[str, float]]:
    """Evaluate all trained models and return a comparison table.

    Args:
        models: Dict of {model_name: fitted_estimator}.
        X_test: Test feature matrix.
        y_test: Test target vector.

    Returns:
        Nested dict: {model_name: {metric: score}}.
    """
    all_metrics = {}
    for name, model in models.items():
        all_metrics[name] = evaluate_model(model, X_test, y_test, name)

    return all_metrics


def select_best_model(
    all_metrics: Dict[str, Dict[str, float]],
    primary_metric: str = "recall",
) -> Tuple[str, Dict[str, float]]:
    """Select the best model based on the primary healthcare metric.

    Args:
        all_metrics: Nested dict from evaluate_all_models.
        primary_metric: Metric to sort by (default: 'recall').

    Returns:
        Tuple of (best_model_name, best_model_metrics).
    """
    ranked = sorted(
        all_metrics.items(),
        key=lambda x: x[1].get(primary_metric, 0),
        reverse=True,
    )
    best_name, best_metrics = ranked[0]

    logger.info(
        "Best model: %s (primary metric: %s = %.4f)",
        best_name, primary_metric, best_metrics[primary_metric],
    )
    logger.info("Ranking:")
    for i, (name, metrics) in enumerate(ranked, 1):
        logger.info(
            "  %d. %s — %s: %.4f, F1: %.4f, AUC: %.4f",
            i, name, primary_metric, metrics.get(primary_metric, 0),
            metrics.get("f1", 0), metrics.get("roc_auc", 0),
        )

    return best_name, best_metrics


def plot_confusion_matrices(
    models: Dict[str, object],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Plot confusion matrices for all models side-by-side."""
    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4.5))
    if n_models == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Disease", "Disease"],
            yticklabels=["No Disease", "Disease"],
            ax=ax, cbar=False,
        )
        ax.set_title(f"{name}\nConfusion Matrix", fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle("Model Comparison — Confusion Matrices", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrices.png", dpi=EDA_DPI)
    plt.close(fig)
    logger.info("Saved confusion matrices plot.")


def plot_roc_curves(
    models: Dict[str, object],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Plot ROC curves for all models on a single figure."""
    fig, ax = plt.subplots(figsize=(10, 8))

    for name, model in models.items():
        try:
            y_proba = model.predict_proba(X_test)[:, 1]
        except (AttributeError, NotImplementedError):
            y_proba = model.predict(X_test)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate (1 — Specificity)", fontsize=12)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=12)
    ax.set_title("ROC Curves — Model Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "roc_curves.png", dpi=EDA_DPI)
    plt.close(fig)
    logger.info("Saved ROC curves plot.")


def plot_metric_comparison(
    all_metrics: Dict[str, Dict[str, float]],
) -> None:
    """Grouped bar chart comparing all models across all metrics."""
    models_list = list(all_metrics.keys())
    metrics_list = list(METRIC_LABELS.keys())

    x = np.arange(len(models_list))
    width = 0.15

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, metric in enumerate(metrics_list):
        values = [all_metrics[m].get(metric, 0) for m in models_list]
        bars = ax.bar(x + i * width, values, width, label=METRIC_LABELS[metric])

        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=7, rotation=45,
            )

    ax.set_xticks(x + width * (len(metrics_list) - 1) / 2)
    ax.set_xticklabels(models_list, fontsize=10)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "metric_comparison.png", dpi=EDA_DPI)
    plt.close(fig)
    logger.info("Saved metric comparison bar chart.")
