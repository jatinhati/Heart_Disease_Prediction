# =============================================================================
# Model Explainability Module (SHAP)
# =============================================================================
# SHAP (SHapley Additive exPlanations) provides interpretable insights into
# model predictions using cooperative game theory.
#
# WHY SHAP for healthcare?
#   - Medical ML models are "black boxes" — clinicians won't trust them
#     without explanations.
#   - SHAP shows which features drove each prediction (local explainability)
#     and which features are most important overall (global explainability).
#   - SHAP values are consistent, accurate, and theoretically grounded.
#   - Regulatory bodies (HIPAA, GDPR) increasingly demand explainability.
#
# WHAT we generate:
#   - SHAP Summary plot: global feature importance + direction of impact.
#   - SHAP Bar plot: mean absolute SHAP values.
#   - SHAP Waterfall plot: per-instance explanation (for a few test samples).
#   - SHAP Dependence plot: how a feature's value affects prediction.

import logging
from typing import Optional, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from training.config import REPORTS_DIR, EDA_DPI, COLUMN_LABELS, FINAL_FEATURES

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """Wrapper around SHAP for model interpretation."""

    def __init__(self, model: Any, X_train: pd.DataFrame, X_test: pd.DataFrame):
        """Initialize the explainer.

        Args:
            model: Trained model (must be tree-based or have coef_).
            X_train: Training data for background distribution.
            X_test: Test data to explain.
        """
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.explainer: Optional[shap.Explainer] = None
        self.shap_values: Optional[np.ndarray] = None

    def compute(self) -> np.ndarray:
        """Compute SHAP values for the test set.

        Automatically selects the appropriate explainer type:
          - TreeExplainer for tree-based models (XGBoost, RF, DT)
          - LinearExplainer for linear models (LR, SVM with linear kernel)
          - KernelExplainer as a fallback (model-agnostic, slower)
        """
        logger.info("Computing SHAP values...")

        try:
            from xgboost import XGBModel
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.tree import DecisionTreeClassifier
            from sklearn.linear_model import LogisticRegression

            if isinstance(self.model, (XGBModel, RandomForestClassifier, DecisionTreeClassifier)):
                self.explainer = shap.TreeExplainer(self.model)
                self.shap_values = self.explainer.shap_values(self.X_test)
                logger.info("Using TreeExplainer.")

            elif isinstance(self.model, LogisticRegression):
                self.explainer = shap.LinearExplainer(self.model, self.X_train)
                self.shap_values = self.explainer.shap_values(self.X_test)
                logger.info("Using LinearExplainer.")

            else:
                self.explainer = shap.KernelExplainer(
                    self.model.predict_proba, self.X_train[:100]
                )
                self.shap_values = self.explainer.shap_values(self.X_test[:100])
                logger.info("Using KernelExplainer (sampled).")

        except Exception as e:
            logger.warning(
                "Auto-explainer failed (%s). Falling back to KernelExplainer.",
                str(e),
            )
            self.explainer = shap.KernelExplainer(
                self.model.predict_proba, self.X_train[:50]
            )
            self.shap_values = self.explainer.shap_values(self.X_test[:50])

        return self.shap_values

    def plot_summary(self) -> None:
        """SHAP summary plot: feature importance + effect direction."""
        if self.shap_values is None:
            self.compute()

        fig = plt.figure(figsize=(12, 8))
        shap.summary_plot(
            self.shap_values,
            self.X_test,
            feature_names=self._get_feature_names(),
            show=False,
            max_display=15,
        )
        plt.title("SHAP Summary — Feature Impact on Predictions", fontsize=14, fontweight="bold")
        fig.savefig(REPORTS_DIR / "shap_summary.png", dpi=EDA_DPI, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved: shap_summary.png")

    def plot_bar(self) -> None:
        """SHAP bar plot: mean absolute SHAP value per feature."""
        if self.shap_values is None:
            self.compute()

        fig = plt.figure(figsize=(10, 6))
        shap.summary_plot(
            self.shap_values,
            self.X_test,
            feature_names=self._get_feature_names(),
            plot_type="bar",
            show=False,
            max_display=15,
        )
        plt.title("Mean |SHAP Value| — Global Feature Importance", fontsize=14, fontweight="bold")
        fig.savefig(REPORTS_DIR / "shap_bar.png", dpi=EDA_DPI, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved: shap_bar.png")

    def plot_waterfall(self, instance_idx: int = 0) -> None:
        """Waterfall plot explaining a single prediction.

        Args:
            instance_idx: Index of the test instance to explain.
        """
        if self.shap_values is None:
            self.compute()

        if isinstance(self.shap_values, list):
            # Models returning SHAP values per class (binary: list of 2)
            sv = self.shap_values[1]  # Positive class
        else:
            sv = self.shap_values

        if instance_idx >= len(sv):
            instance_idx = 0
            logger.warning("Instance index out of range, defaulting to 0.")

        fig = plt.figure(figsize=(12, 6))
        shap.waterfall_plot(
            shap.Explanation(
                values=sv[instance_idx],
                base_values=self.explainer.expected_value
                if not isinstance(self.explainer.expected_value, list)
                else self.explainer.expected_value[1],
                data=self.X_test.iloc[instance_idx].values,
                feature_names=self._get_feature_names(),
            ),
            show=False,
            max_display=15,
        )
        plt.title(
            f"SHAP Waterfall — Instance {instance_idx}",
            fontsize=14, fontweight="bold",
        )
        fig.savefig(
            REPORTS_DIR / f"shap_waterfall_instance_{instance_idx}.png",
            dpi=EDA_DPI, bbox_inches="tight",
        )
        plt.close(fig)
        logger.info("Saved: shap_waterfall_instance_%d.png", instance_idx)

    def plot_dependence(self, feature: str = "bmi") -> None:
        """SHAP dependence plot for a specific feature.

        Args:
            feature: Feature name to plot dependence for.
        """
        if self.shap_values is None:
            self.compute()

        if isinstance(self.shap_values, list):
            sv = self.shap_values[1]
        else:
            sv = self.shap_values

        feature_idx = self._get_feature_names().index(feature)
        fig = plt.figure(figsize=(10, 6))
        shap.dependence_plot(
            feature_idx,
            sv,
            self.X_test,
            feature_names=self._get_feature_names(),
            show=False,
        )
        plt.title(
            f"SHAP Dependence — {COLUMN_LABELS.get(feature, feature)}",
            fontsize=14, fontweight="bold",
        )
        fig.savefig(
            REPORTS_DIR / f"shap_dependence_{feature}.png",
            dpi=EDA_DPI, bbox_inches="tight",
        )
        plt.close(fig)
        logger.info("Saved: shap_dependence_%s.png", feature)

    def _get_feature_names(self) -> list:
        """Get feature names from the test DataFrame."""
        return list(self.X_test.columns)

    def generate_feature_importance_from_model(
        self, model, feature_names: list
    ) -> None:
        """Generate model-native feature importance plot (for tree models)."""
        fig, ax = plt.subplots(figsize=(10, 8))

        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]
            ax.barh(
                [feature_names[i] for i in indices],
                importances[indices],
                color="#3498db", edgecolor="black",
            )
            ax.set_xlabel("Importance", fontsize=12)
            ax.set_title("Feature Importance (Tree-Based Model)", fontsize=14, fontweight="bold")
            ax.invert_yaxis()
            fig.tight_layout()
            fig.savefig(REPORTS_DIR / "feature_importance_tree.png", dpi=EDA_DPI)
            logger.info("Saved: feature_importance_tree.png")

        elif hasattr(model, "coef_"):
            coefs = model.coef_.flatten()
            indices = np.argsort(np.abs(coefs))[::-1]
            colors = ["#e74c3c" if c < 0 else "#2ecc71" for c in coefs[indices]]
            ax.barh(
                [feature_names[i] for i in indices],
                coefs[indices],
                color=colors, edgecolor="black",
            )
            ax.set_xlabel("Coefficient Value", fontsize=12)
            ax.set_title("Feature Importance (Linear Model Coefficients)", fontsize=14, fontweight="bold")
            ax.invert_yaxis()
            ax.axvline(0, color="black", lw=0.8)
            fig.tight_layout()
            fig.savefig(REPORTS_DIR / "feature_importance_coefficients.png", dpi=EDA_DPI)
            logger.info("Saved: feature_importance_coefficients.png")

        plt.close(fig)
