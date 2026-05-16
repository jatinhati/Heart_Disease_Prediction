# =============================================================================
# Data Loader Module
# =============================================================================
# Responsible for loading the raw dataset with proper error handling,
# logging, and initial validation. This modules ensures the dataset
# exists, has the expected shape, and contains the required columns.

import logging
from typing import Tuple

import pandas as pd

from training.config import DATA_FILE, DATA_SEPARATOR, TARGET_COLUMN, ID_COLUMN

logger = logging.getLogger(__name__)


def load_raw_data() -> pd.DataFrame:
    """Load the raw CSV dataset from disk.

    Returns:
        DataFrame containing the raw dataset.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        pd.errors.EmptyDataError: If the dataset file is empty.
        ValueError: If required columns are missing.
    """
    logger.info("Loading dataset from: %s", DATA_FILE)

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_FILE}")

    df = pd.read_csv(DATA_FILE, sep=DATA_SEPARATOR)

    logger.info("Dataset loaded successfully. Shape: %s", df.shape)

    required_cols = {ID_COLUMN, TARGET_COLUMN}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    logger.info("Columns: %s", list(df.columns))
    logger.info("Target distribution:\n%s", df[TARGET_COLUMN].value_counts().to_dict())

    return df


def get_feature_target_split(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate features from target variable.

    Args:
        df: DataFrame containing both features and target.

    Returns:
        Tuple of (feature_matrix, target_series).
    """
    X = df.drop(columns=[TARGET_COLUMN, ID_COLUMN], errors="ignore")
    y = df[TARGET_COLUMN]
    logger.info("Feature matrix shape: %s, Target shape: %s", X.shape, y.shape)
    return X, y
