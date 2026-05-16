# =============================================================================
# Model Training & Hyperparameter Tuning Module
# =============================================================================
# Trains and tunes multiple classifiers using cross-validated search.
#
# WHY multiple models?
#   - No single algorithm dominates every healthcare dataset.
#   - Logistic Regression provides interpretable baseline.
#   - Tree ensembles (RF, XGBoost) capture non-linear interactions.
#   - SVM works well in high-dimensional spaces.
#   - Comparing 5 models gives a reliable performance baseline.
#
# WHY cross-validation?
#   - Avoids overfitting to a single train/test split.
#   - Provides more reliable performance estimates.
#   - Essential for small-to-medium medical datasets.
#
# WHY GridSearchCV / RandomizedSearchCV?
#   - Manually setting hyperparameters rarely finds the optimum.
#   - Systematic search ensures we find a strong configuration.
#   - RandomizedSearchCV is used for large search spaces (efficient).

import logging
import importlib
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.base import BaseEstimator

from training.config import (
    MODELS,
    CV_FOLDS,
    CV_SCORING,
    GRID_SEARCH_TYPE,
    N_ITER_SEARCH,
    RANDOM_STATE,
    MODELS_DIR,
)

logger = logging.getLogger(__name__)

# Scorers for evaluation
SCORERS = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def _instantiate_model(model_config: Dict[str, Any]) -> BaseEstimator:
    """Dynamically import and instantiate a model class from its string path."""
    module_path, class_name = model_config["class"].rsplit(".", 1)
    module = importlib.import_module(module_path)
    model_class = getattr(module, class_name)
    return model_class(**model_config.get("fixed", {}))


def _build_search(model_config: Dict[str, Any], model: BaseEstimator):
    """Build GridSearchCV or RandomizedSearchCV depending on config."""
    cv_strategy = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )

    if GRID_SEARCH_TYPE == "random":
        return RandomizedSearchCV(
            estimator=model,
            param_distributions=model_config["params"],
            n_iter=N_ITER_SEARCH,
            cv=cv_strategy,
            scoring=SCORERS,
            refit=CV_SCORING,
            verbose=0,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    else:
        return GridSearchCV(
            estimator=model,
            param_grid=model_config["params"],
            cv=cv_strategy,
            scoring=SCORERS,
            refit=CV_SCORING,
            verbose=0,
            n_jobs=-1,
        )


def train_and_tune(
    X_train: pd.DataFrame, y_train: pd.Series,
) -> Dict[str, Any]:
    """Train and tune all configured models.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.

    Returns:
        Dictionary mapping model names to their tuning results:
        {
            "Logistic Regression": {
                "best_estimator": <fitted model>,
                "best_params": {...},
                "best_score": 0.85,
                "cv_results": {...},
            },
            ...
        }
    """
    results: Dict[str, Any] = {}

    for model_name, model_config in MODELS.items():
        logger.info("=" * 60)
        logger.info("Training: %s", model_name)
        logger.info("=" * 60)

        try:
            model = _instantiate_model(model_config)
            search = _build_search(model_config, model)

            logger.info(
                "Search space: %d combinations. Using %s.",
                _count_params(model_config["params"]),
                GRID_SEARCH_TYPE.upper(),
            )

            search.fit(X_train, y_train)

            results[model_name] = {
                "best_estimator": search.best_estimator_,
                "best_params": search.best_params_,
                "best_score": search.best_score_,
                "cv_results": search.cv_results_,
            }

            logger.info(
                "Best %s (CV): %.4f | Params: %s",
                CV_SCORING,
                search.best_score_,
                search.best_params_,
            )

        except Exception as e:
            logger.error("Failed to train %s: %s", model_name, str(e), exc_info=True)
            results[model_name] = {"error": str(e)}

    return results


def _count_params(param_grid: Dict[str, list]) -> int:
    """Count total number of parameter combinations."""
    total = 1
    for v in param_grid.values():
        total *= len(v)
    return total


def save_model(model: BaseEstimator, preprocessor: Any, filepath=None) -> str:
    """Serialize the best model and preprocessor to disk.

    Args:
        model: Trained sklearn-compatible estimator.
        preprocessor: Fitted Preprocessor instance.
        filepath: Optional path; defaults to MODELS_DIR / best_model.pkl

    Returns:
        Path string where the model was saved.
    """
    import joblib

    if filepath is None:
        filepath = MODELS_DIR / "best_model.pkl"

    artifact = {
        "model": model,
        "preprocessor": preprocessor,
        "feature_names": getattr(model, "feature_names_in_", None),
    }
    joblib.dump(artifact, filepath)
    logger.info("Model saved to: %s", filepath)
    return str(filepath)
