# =============================================================================
# Exploratory Data Analysis Module
# =============================================================================
# Generates publication-quality visualizations to understand:
#   - Target variable distribution (class balance)
#   - Feature distributions (histograms)
#   - Correlations between features (heatmap)
#   - Categorical feature relationships (count plots)
#
# These plots help identify data quality issues, skewness, class imbalance,
# and potential predictive relationships before modeling.

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from training.config import (
    REPORTS_DIR,
    EDA_FIGURE_SIZE,
    EDA_PALETTE,
    EDA_DPI,
    TARGET_COLUMN,
    COLUMN_LABELS,
)

logger = logging.getLogger(__name__)


class EDA:
    """Generates and saves EDA plots to the reports/ directory."""

    def __init__(self, output_dir: Path = REPORTS_DIR):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid", palette=EDA_PALETTE)

    def generate_all(self, df: pd.DataFrame) -> None:
        """Run all EDA visualizations."""
        logger.info("Starting EDA — generating all plots...")
        self.plot_target_distribution(df)
        self.plot_histograms(df)
        self.plot_correlation_heatmap(df)
        self.plot_count_plots(df)
        self.plot_numerical_distributions(df)
        self.plot_boxplots(df)
        logger.info("EDA complete. Plots saved to: %s", self.output_dir)

    def plot_target_distribution(self, df: pd.DataFrame) -> None:
        """Bar plot of the target variable to check class balance."""
        fig, ax = plt.subplots(figsize=(8, 5))
        counts = df[TARGET_COLUMN].value_counts()
        bars = ax.bar(
            ["No Disease (0)", "Disease (1)"],
            counts.values,
            color=["#2ecc71", "#e74c3c"],
            edgecolor="black",
            width=0.5,
        )
        for bar, count in zip(bars, counts.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 200,
                f"{count}\n({count / len(df) * 100:.1f}%)",
                ha="center", va="bottom", fontweight="bold",
            )
        ax.set_title("Target Variable Distribution", fontsize=14, fontweight="bold")
        ax.set_ylabel("Count")
        ax.set_xlabel("Cardiovascular Disease")
        fig.tight_layout()
        fig.savefig(self.output_dir / "target_distribution.png", dpi=EDA_DPI)
        plt.close(fig)
        logger.info("Saved: target_distribution.png")

    def plot_histograms(self, df: pd.DataFrame) -> None:
        """Histograms of all numeric features to understand distributions."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude = [TARGET_COLUMN, "id"]
        numeric_cols = [c for c in numeric_cols if c not in exclude]

        n_cols = 4
        n_rows = int(np.ceil(len(numeric_cols) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3 * n_rows))
        axes = axes.flatten()

        for i, col in enumerate(numeric_cols):
            label = COLUMN_LABELS.get(col, col)
            ax = axes[i]
            df[col].hist(bins=50, ax=ax, color="#3498db", edgecolor="black", alpha=0.7)
            ax.set_title(label, fontsize=11, fontweight="bold")
            ax.set_xlabel("")
            ax.set_ylabel("Frequency")

        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])

        fig.suptitle("Feature Distributions — Histograms", fontsize=16, fontweight="bold", y=1.02)
        fig.tight_layout()
        fig.savefig(self.output_dir / "histograms.png", dpi=EDA_DPI, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved: histograms.png")

    def plot_correlation_heatmap(self, df: pd.DataFrame) -> None:
        """Correlation heatmap showing linear relationships between features."""
        exclude = ["id"]
        corr_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]
        corr_matrix = df[corr_cols].corr()

        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        fig, ax = plt.subplots(figsize=(14, 12))
        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            square=True,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
            ax=ax,
        )
        ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)
        fig.tight_layout()
        fig.savefig(self.output_dir / "correlation_heatmap.png", dpi=EDA_DPI)
        plt.close(fig)
        logger.info("Saved: correlation_heatmap.png")

    def plot_count_plots(self, df: pd.DataFrame) -> None:
        """Count plots for categorical features split by target class."""
        categorical = ["cholesterol", "gluc", "smoke", "alco", "active", "gender"]

        n_cols = 3
        n_rows = int(np.ceil(len(categorical) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
        axes = axes.flatten()

        for i, col in enumerate(categorical):
            ax = axes[i]
            label = COLUMN_LABELS.get(col, col)
            sns.countplot(
                data=df, x=col, hue=TARGET_COLUMN,
                palette={0: "#2ecc71", 1: "#e74c3c"},
                edgecolor="black", ax=ax,
            )
            ax.set_title(f"{label} by Target", fontsize=12, fontweight="bold")
            ax.set_xlabel(label)
            ax.set_ylabel("Count")
            ax.legend(title="Disease", labels=["No", "Yes"])

            for container in ax.containers:
                ax.bar_label(container, fontsize=8)

        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])

        fig.suptitle(
            "Categorical Feature Distributions by Target Class",
            fontsize=16, fontweight="bold", y=1.02,
        )
        fig.tight_layout()
        fig.savefig(self.output_dir / "count_plots.png", dpi=EDA_DPI, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved: count_plots.png")

    def plot_numerical_distributions(self, df: pd.DataFrame) -> None:
        """Distribution of key numerical features split by target (KDE plots)."""
        numerical = ["age_years", "bmi", "ap_hi", "ap_lo", "pulse_pressure", "map"]

        n_cols = 3
        n_rows = int(np.ceil(len(numerical) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
        axes = axes.flatten()

        for i, col in enumerate(numerical):
            ax = axes[i]
            label = COLUMN_LABELS.get(col, col)
            for target_val, color, label_text in [
                (0, "#2ecc71", "No Disease"),
                (1, "#e74c3c", "Disease"),
            ]:
                subset = df[df[TARGET_COLUMN] == target_val][col].dropna()
                sns.kdeplot(subset, ax=ax, color=color, label=label_text, fill=True, alpha=0.2)
            ax.set_title(f"{label} by Target", fontsize=12, fontweight="bold")
            ax.set_xlabel(label)
            ax.set_ylabel("Density")
            ax.legend()

        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])

        fig.suptitle(
            "Numerical Feature Distributions by Target Class",
            fontsize=16, fontweight="bold", y=1.02,
        )
        fig.tight_layout()
        fig.savefig(self.output_dir / "numerical_distributions_kde.png", dpi=EDA_DPI, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved: numerical_distributions_kde.png")

    def plot_boxplots(self, df: pd.DataFrame) -> None:
        """Boxplots for outlier detection across features split by target."""
        numerical = ["age_years", "bmi", "ap_hi", "ap_lo", "height", "weight"]

        n_cols = 3
        n_rows = int(np.ceil(len(numerical) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
        axes = axes.flatten()

        for i, col in enumerate(numerical):
            ax = axes[i]
            label = COLUMN_LABELS.get(col, col)
            sns.boxplot(
                data=df, x=TARGET_COLUMN, y=col,
                palette={0: "#2ecc71", 1: "#e74c3c"},
                hue=TARGET_COLUMN, legend=False,
                ax=ax,
            )
            ax.set_title(f"{label} Boxplot", fontsize=12, fontweight="bold")
            ax.set_xlabel("Disease")
            ax.set_ylabel(label)

        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])

        fig.suptitle(
            "Boxplots — Outlier Visualization by Target Class",
            fontsize=16, fontweight="bold", y=1.02,
        )
        fig.tight_layout()
        fig.savefig(self.output_dir / "boxplots.png", dpi=EDA_DPI, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved: boxplots.png")
