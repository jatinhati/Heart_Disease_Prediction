# =============================================================================
# End-to-End Training Pipeline Orchestrator
# =============================================================================
# Coordinates every step of the ML workflow:
#   1. Load data
#   2. Preprocess (clean → engineer → scale)
#   3. EDA (visualizations)
#   4. Train/test split
#   5. Train & tune multiple models
#   6. Evaluate all models
#   7. Select best model
#   8. Explain with SHAP
#   9. Save the best model + preprocessor
#
# This module acts as the "main controller" — each step is delegated to
# its dedicated module so code stays modular, testable, and readable.

import logging
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from training.config import (
    TARGET_COLUMN,
    ID_COLUMN,
    TEST_SIZE,
    RANDOM_STATE,
    MODELS_DIR,
    REPORTS_DIR,
    FINAL_FEATURES,
)
from training.data_loader import load_raw_data
from training.preprocessor import Preprocessor
from training.eda import EDA
from training.model_trainer import train_and_tune, save_model
from training.evaluator import (
    evaluate_all_models,
    select_best_model,
    plot_confusion_matrices,
    plot_roc_curves,
    plot_metric_comparison,
)
from training.explainer import SHAPExplainer

logger = logging.getLogger(__name__)


def run_pipeline() -> None:
    """Execute the complete training pipeline end-to-end."""
    logger.info("=" * 70)
    logger.info("HEART DISEASE PREDICTION — TRAINING PIPELINE START")
    logger.info("=" * 70)

    # ------------------------------------------------------------------
    # Step 1: Load Data
    # ------------------------------------------------------------------
    logger.info("\n" + "-" * 50)
    logger.info("STEP 1/9: Loading data")
    logger.info("-" * 50)

    df = load_raw_data()

    # ------------------------------------------------------------------
    # Step 2: Preprocess Data
    # ------------------------------------------------------------------
    logger.info("\n" + "-" * 50)
    logger.info("STEP 2/9: Preprocessing data")
    logger.info("-" * 50)

    preprocessor = Preprocessor()
    df_clean = preprocessor.fit_transform(df)

    # ------------------------------------------------------------------
    # Step 3: Exploratory Data Analysis
    # ------------------------------------------------------------------
    logger.info("\n" + "-" * 50)
    logger.info("STEP 3/9: Exploratory Data Analysis")
    logger.info("-" * 50)

    eda = EDA()
    eda.generate_all(df_clean)

    # ------------------------------------------------------------------
    # Step 4: Train/Test Split
    # ------------------------------------------------------------------
    logger.info("\n" + "-" * 50)
    logger.info("STEP 4/9: Splitting data (test_size=%.2f)", TEST_SIZE)
    logger.info("-" * 50)

    # Use only the final feature set
    available_features = [c for c in FINAL_FEATURES if c in df_clean.columns]
    X = df_clean[available_features]
    y = df_clean[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,  # Preserve class distribution
    )

    logger.info(
        "Train: %d | Test: %d | Features: %d",
        len(X_train), len(X_test), X_train.shape[1],
    )

    # ------------------------------------------------------------------
    # Step 5: Train & Tune Models
    # ------------------------------------------------------------------
    logger.info("\n" + "-" * 50)
    logger.info("STEP 5/9: Training & tuning models")
    logger.info("-" * 50)

    tuning_results = train_and_tune(X_train, y_train)

    # Separate successful models from failures
    trained_models = {}
    for name, result in tuning_results.items():
        if "best_estimator" in result:
            trained_models[name] = result["best_estimator"]
        else:
            logger.warning("Skipping %s — training failed: %s", name, result.get("error"))

    if not trained_models:
        logger.error("No models trained successfully. Aborting.")
        return

    # ------------------------------------------------------------------
    # Step 6: Evaluate Models
    # ------------------------------------------------------------------
    logger.info("\n" + "-" * 50)
    logger.info("STEP 6/9: Evaluating models")
    logger.info("-" * 50)

    all_metrics = evaluate_all_models(trained_models, X_test, y_test)

    # Generate evaluation plots
    plot_confusion_matrices(trained_models, X_test, y_test)
    plot_roc_curves(trained_models, X_test, y_test)
    plot_metric_comparison(all_metrics)

    # ------------------------------------------------------------------
    # Step 7: Select Best Model
    # ------------------------------------------------------------------
    logger.info("\n" + "-" * 50)
    logger.info("STEP 7/9: Selecting best model")
    logger.info("-" * 50)

    best_name, best_metrics = select_best_model(all_metrics, primary_metric="recall")
    best_model = trained_models[best_name]

    logger.info("\n>>> Best Model: %s", best_name)
    logger.info(">>> Metrics:")
    for metric, value in best_metrics.items():
        logger.info("    %-15s: %.4f", metric, value)

    # ------------------------------------------------------------------
    # Step 8: Model Explainability (SHAP)
    # ------------------------------------------------------------------
    logger.info("\n" + "-" * 50)
    logger.info("STEP 8/9: Model explainability with SHAP")
    logger.info("-" * 50)

    explainer = SHAPExplainer(best_model, X_train, X_test)

    try:
        explainer.compute()
        explainer.plot_summary()
        explainer.plot_bar()
        explainer.plot_waterfall(instance_idx=0)
        explainer.plot_waterfall(instance_idx=42)
        for feat in ["bmi", "age_years", "ap_hi", "pulse_pressure"]:
            if feat in X_test.columns:
                explainer.plot_dependence(feat)

        explainer.generate_feature_importance_from_model(
            best_model, list(X_test.columns)
        )
    except Exception as e:
        logger.warning("SHAP analysis incomplete: %s", str(e), exc_info=True)

    # ------------------------------------------------------------------
    # Step 9: Save Model
    # ------------------------------------------------------------------
    logger.info("\n" + "-" * 50)
    logger.info("STEP 9/9: Saving model")
    logger.info("-" * 50)

    model_path = save_model(best_model, preprocessor)
    logger.info("Model saved to: %s", model_path)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 70)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 70)
    logger.info("Best model: %s", best_name)
    logger.info("Recall:     %.4f", best_metrics.get("recall", 0))
    logger.info("Precision:  %.4f", best_metrics.get("precision", 0))
    logger.info("F1-Score:   %.4f", best_metrics.get("f1", 0))
    logger.info("ROC-AUC:    %.4f", best_metrics.get("roc_auc", 0))
    logger.info("Reports:    %s", REPORTS_DIR)
    logger.info("Model:      %s", model_path)
