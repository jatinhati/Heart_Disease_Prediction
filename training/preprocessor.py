# =============================================================================
# Data Preprocessor Module
# =============================================================================
# Handles all data cleaning and feature engineering:
#   - Missing value detection and handling
#   - Duplicate removal
#   - Outlier detection using IQR and domain-knowledge clipping
#   - Age conversion from days to years
#   - Feature engineering (BMI, Pulse Pressure, Mean Arterial Pressure)
#   - Feature scaling
#
# WHY each step matters:
#   - Outliers in BP and anthropometric data are common in medical datasets
#     and can severely degrade model performance if not handled.
#   - BMI is a well-established cardiovascular risk factor that captures
#     weight-for-height better than raw weight or height alone.
#   - Pulse pressure (systolic - diastolic) is an independent predictor
#     of cardiovascular mortality.
#   - Mean Arterial Pressure approximates average BP over the cardiac cycle.

import logging
from typing import Tuple, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

from training.config import (
    RAW_FEATURES,
    ENGINEERED_FEATURES,
    IQR_MULTIPLIER,
    BP_LOWER, BP_UPPER,
    HEIGHT_LOWER, HEIGHT_UPPER,
    WEIGHT_LOWER, WEIGHT_UPPER,
    DAYS_IN_YEAR,
    SCALER_TYPE,
    RANDOM_STATE,
)

logger = logging.getLogger(__name__)

SCALER_MAP = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}


class Preprocessor:
    """Encapsulates all preprocessing logic with a .transform() method
    so this object can be saved alongside the trained model for inference."""

    def __init__(self):
        self.scaler = SCALER_MAP.get(SCALER_TYPE, StandardScaler)()
        self._fitted = False
        self._scaled_cols: Optional[List[str]] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(
        self, df: pd.DataFrame, fit_scaler: bool = True
    ) -> pd.DataFrame:
        """Clean, engineer, and optionally fit + transform the scaler.

        Args:
            df: Raw DataFrame with columns from RAW_FEATURES + TARGET.
            fit_scaler: If True, fit the scaler on this data.

        Returns:
            Preprocessed DataFrame with engineered features.
        """
        df = df.copy()
        n_before = len(df)

        df = self._remove_duplicates(df)
        df = self._handle_missing(df)
        df = self._clip_outliers_domain(df)
        df = self._remove_outliers_iqr(df)
        df = self._convert_age(df)
        df = self._engineer_features(df)

        logger.info(
            "Preprocessing complete: %d rows removed (%d -> %d)",
            n_before - len(df), n_before, len(df),
        )

        if fit_scaler:
            self._fit_scaler(df)

        if self._fitted:
            df = self._apply_scaler(df)

        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply pre-fitting transform for inference (no fitting)."""
        if not self._fitted:
            raise RuntimeError("Preprocessor not fitted. Call fit_transform first.")
        return self.fit_transform(df, fit_scaler=False)

    # ------------------------------------------------------------------
    # Step 1: Duplicate Removal
    # ------------------------------------------------------------------

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        n_dup = df.duplicated().sum()
        if n_dup > 0:
            df = df.drop_duplicates()
            logger.info("Removed %d duplicate rows.", n_dup)
        else:
            logger.info("No duplicate rows found.")
        return df

    # ------------------------------------------------------------------
    # Step 2: Missing Value Handling
    # ------------------------------------------------------------------

    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Check for missing values. If any exist, drop or impute."""
        missing_counts = df.isnull().sum()
        missing_cols = missing_counts[missing_counts > 0]
        if len(missing_cols) > 0:
            logger.warning("Missing values found:\n%s", missing_cols)
            # If missing values are few, drop; otherwise median impute
            total_missing = missing_counts.sum()
            if total_missing < 0.01 * len(df):
                df = df.dropna()
                logger.info("Dropped %d rows with missing values.", total_missing)
            else:
                for col in missing_cols.index:
                    med = df[col].median()
                    df[col] = df[col].fillna(med)
                    logger.info("Imputed column '%s' with median: %.2f", col, med)
        else:
            logger.info("No missing values detected.")
        return df

    # ------------------------------------------------------------------
    # Step 3: Domain-Knowledge Outlier Clipping
    # ------------------------------------------------------------------

    def _clip_outliers_domain(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clip physiologically impossible values based on domain knowledge."""
        logger.info(
            "Clipping outliers — BP:[%d,%d] Ht:[%d,%d] Wt:[%d,%d]",
            BP_LOWER, BP_UPPER, HEIGHT_LOWER, HEIGHT_UPPER,
            WEIGHT_LOWER, WEIGHT_UPPER,
        )
        df["ap_hi"] = df["ap_hi"].clip(BP_LOWER, BP_UPPER)
        df["ap_lo"] = df["ap_lo"].clip(BP_LOWER, BP_UPPER)
        df["height"] = df["height"].clip(HEIGHT_LOWER, HEIGHT_UPPER)
        df["weight"] = df["weight"].clip(WEIGHT_LOWER, WEIGHT_UPPER)

        # Remove rows where diastolic > systolic (physiologically impossible)
        invalid_bp = df["ap_lo"] > df["ap_hi"]
        n_invalid = invalid_bp.sum()
        if n_invalid > 0:
            df = df[~invalid_bp]
            logger.warning("Removed %d rows where diastolic > systolic.", n_invalid)

        return df

    # ------------------------------------------------------------------
    # Step 4: Statistical Outlier Removal (IQR)
    # ------------------------------------------------------------------

    def _remove_outliers_iqr(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove rows with values beyond IQR-based thresholds
        for continuous numerical features."""
        continuous_cols = ["height", "weight", "ap_hi", "ap_lo"]
        before = len(df)

        for col in continuous_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - IQR_MULTIPLIER * IQR
            upper = Q3 + IQR_MULTIPLIER * IQR
            outliers = (df[col] < lower) | (df[col] > upper)
            n_out = outliers.sum()
            if n_out > 0:
                df = df[~outliers]
                logger.info(
                    "IQR filter '%s': removed %d outliers (bounds: [%.2f, %.2f])",
                    col, n_out, lower, upper,
                )

        removed = before - len(df)
        if removed:
            logger.info("IQR removal complete: %d rows removed total.", removed)
        return df

    # ------------------------------------------------------------------
    # Step 5: Age Conversion
    # ------------------------------------------------------------------

    def _convert_age(self, df: pd.DataFrame) -> pd.DataFrame:
        """Age is recorded in days. Convert to years for interpretability."""
        df["age_years"] = (df["age"] / DAYS_IN_YEAR).round(1)
        logger.info(
            "Age converted from days to years. Range: [%.1f, %.1f]",
            df["age_years"].min(), df["age_years"].max(),
        )
        return df

    # ------------------------------------------------------------------
    # Step 6: Feature Engineering
    # ------------------------------------------------------------------

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create clinically meaningful features."""
        # BMI = weight(kg) / (height(m))^2
        df["bmi"] = df["weight"] / ((df["height"] / 100) ** 2)
        logger.info(
            "BMI computed. Range: [%.2f, %.2f]", df["bmi"].min(), df["bmi"].max()
        )

        # Pulse Pressure = systolic - diastolic
        df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]
        logger.info(
            "Pulse Pressure computed. Range: [%.2f, %.2f]",
            df["pulse_pressure"].min(), df["pulse_pressure"].max(),
        )

        # Mean Arterial Pressure ~ diastolic + 1/3 * pulse pressure
        df["map"] = df["ap_lo"] + (df["pulse_pressure"] / 3)
        logger.info(
            "MAP computed. Range: [%.2f, %.2f]", df["map"].min(), df["map"].max()
        )

        return df

    # ------------------------------------------------------------------
    # Step 7: Feature Scaling
    # ------------------------------------------------------------------

    def _fit_scaler(self, df: pd.DataFrame) -> None:
        """Fit the scaler on numerical features."""
        from training.config import FINAL_FEATURES
        available = [c for c in FINAL_FEATURES if c in df.columns]
        # Scale all continuous features plus engineered features
        self._scaled_cols = [
            c for c in available
            if df[c].dtype in (np.float64, np.int64) and c != "gender"
        ]
        # Also scale engineered features
        for ef in ENGINEERED_FEATURES:
            if ef in df.columns and ef not in self._scaled_cols:
                self._scaled_cols.append(ef)

        logger.info("Fitting scaler on columns: %s", self._scaled_cols)
        self.scaler.fit(df[self._scaled_cols])
        self._fitted = True

    def _apply_scaler(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform numerical features using the fitted scaler."""
        df = df.copy()
        df[self._scaled_cols] = self.scaler.transform(df[self._scaled_cols])
        logger.info("Scaler applied to %d columns.", len(self._scaled_cols))
        return df
