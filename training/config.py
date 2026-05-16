# =============================================================================
# Project Configuration
# =============================================================================
# Centralized configuration for the entire ML pipeline.
# All hyperparameters, file paths, and settings are defined here
# to avoid magic numbers scattered across the codebase.

import os
from pathlib import Path
from typing import Dict, List, Any

# --- Project Paths ----------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
BACKEND_DIR = PROJECT_ROOT / "backend"

# Ensure output directories exist
for _dir in [MODELS_DIR, REPORTS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# --- Dataset ----------------------------------------------------------------
DATA_FILE = DATASET_DIR / "cardio_train.csv"
DATA_SEPARATOR = ";"
TARGET_COLUMN = "cardio"
ID_COLUMN = "id"
RANDOM_STATE = 42
TEST_SIZE = 0.20

# --- Feature Engineering ----------------------------------------------------
# Column mapping for interpretability
COLUMN_LABELS: Dict[str, str] = {
    "age": "Age (days)",
    "gender": "Gender",
    "height": "Height (cm)",
    "weight": "Weight (kg)",
    "ap_hi": "Systolic BP",
    "ap_lo": "Diastolic BP",
    "cholesterol": "Cholesterol",
    "gluc": "Glucose",
    "smoke": "Smoking",
    "alco": "Alcohol",
    "active": "Physical Activity",
    "bmi": "BMI",
    "age_years": "Age (years)",
    "pulse_pressure": "Pulse Pressure",
    "map": "Mean Arterial Pressure",
}

# Features to create during feature engineering
ENGINEERED_FEATURES: List[str] = [
    "bmi",
    "age_years",
    "pulse_pressure",
    "map",
]

# Raw feature columns (excluding id and target)
RAW_FEATURES: List[str] = [
    "age", "gender", "height", "weight",
    "ap_hi", "ap_lo", "cholesterol", "gluc",
    "smoke", "alco", "active",
]

# Final feature set used for modeling (after preprocessing + engineering)
FINAL_FEATURES: List[str] = [
    "gender", "height", "weight", "ap_hi", "ap_lo",
    "cholesterol", "gluc", "smoke", "alco", "active",
    "bmi", "age_years", "pulse_pressure", "map",
]

# --- Preprocessing ----------------------------------------------------------
# Outlier clipping thresholds based on domain knowledge
BP_LOWER = 60    # Minimum plausible systolic BP
BP_UPPER = 250   # Maximum plausible systolic BP
HEIGHT_LOWER = 100  # cm
HEIGHT_UPPER = 225  # cm
WEIGHT_LOWER = 30   # kg
WEIGHT_UPPER = 250  # kg

# IQR multiplier for outlier detection
IQR_MULTIPLIER = 1.5

# Age conversion
DAYS_IN_YEAR = 365.25

# Scaling
SCALER_TYPE = "standard"  # "standard" | "minmax" | "robust"

# --- Models & Hyperparameters -----------------------------------------------
MODELS: Dict[str, Any] = {
    "Logistic Regression": {
        "class": "sklearn.linear_model.LogisticRegression",
        "params": {
            "C": [0.01, 0.1, 1, 10],
            "solver": ["liblinear", "lbfgs"],
            "max_iter": [1000],
            "class_weight": ["balanced", None],
        },
        "fixed": {"random_state": RANDOM_STATE, "n_jobs": -1},
    },
    "Decision Tree": {
        "class": "sklearn.tree.DecisionTreeClassifier",
        "params": {
            "max_depth": [5, 10, 15, 20, None],
            "min_samples_split": [10, 50, 100],
            "min_samples_leaf": [5, 10, 20],
            "criterion": ["gini", "entropy"],
        },
        "fixed": {"random_state": RANDOM_STATE},
    },
    "Random Forest": {
        "class": "sklearn.ensemble.RandomForestClassifier",
        "params": {
            "n_estimators": [100, 200, 300],
            "max_depth": [10, 15, 20, None],
            "min_samples_split": [10, 50],
            "min_samples_leaf": [5, 10],
            "max_features": ["sqrt", "log2"],
        },
        "fixed": {"random_state": RANDOM_STATE, "n_jobs": -1},
    },
    "XGBoost": {
        "class": "xgboost.XGBClassifier",
        "params": {
            "n_estimators": [100, 200, 300],
            "max_depth": [4, 6, 8, 10],
            "learning_rate": [0.01, 0.05, 0.1],
            "subsample": [0.7, 0.8, 1.0],
            "colsample_bytree": [0.7, 0.8, 1.0],
            "reg_alpha": [0, 0.1, 1],
            "reg_lambda": [1, 2, 3],
        },
        "fixed": {
            "random_state": RANDOM_STATE,
            "eval_metric": "logloss",
            "use_label_encoder": False,
            "verbosity": 0,
        },
    },
    "SVM": {
        "class": "sklearn.svm.SVC",
        "params": {
            "C": [0.1, 1, 10],
            "gamma": ["scale", "auto"],
            "kernel": ["rbf", "linear"],
            "class_weight": ["balanced", None],
        },
        "fixed": {
            "random_state": RANDOM_STATE,
            "probability": True,
            "cache_size": 1000,
        },
    },
}

# --- Cross-Validation -------------------------------------------------------
CV_FOLDS = 5
CV_SCORING = "roc_auc"  # Primary metric for hyperparameter selection

# --- Grid Search ------------------------------------------------------------
GRID_SEARCH_TYPE = "random"  # "grid" | "random"
N_ITER_SEARCH = 20  # Only used if GRID_SEARCH_TYPE == "random"

# --- Logging -----------------------------------------------------------------
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

# --- EDA ---------------------------------------------------------------------
EDA_FIGURE_SIZE = (14, 10)
EDA_PALETTE = "viridis"
EDA_DPI = 150
