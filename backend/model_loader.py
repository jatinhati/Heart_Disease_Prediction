# =============================================================================
# Model Loader — Inference Helper
# =============================================================================
# Loads the serialized model + preprocessor from disk and provides
# a clean inference interface for the FastAPI backend.

import logging
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class InferenceModel:
    """Wrapper around the saved model + preprocessor for inference."""

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model: Any = None
        self.preprocessor: Any = None
        self.feature_names: List[str] = []
        self._load()

    def _load(self) -> None:
        """Deserialize the model artifact from disk."""
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        artifact = joblib.load(self.model_path)
        self.model = artifact["model"]
        self.preprocessor = artifact["preprocessor"]
        self.feature_names = artifact.get("feature_names", [])
        logger.info("Model loaded from: %s", self.model_path)

    def predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        """Run inference on a single patient's features.

        Args:
            features: Dictionary of feature_name -> value.

        Returns:
            {
                "prediction": 0 or 1,
                "probability": 0.0 to 1.0,
                "risk": "Low" | "Moderate" | "High",
            }
        """
        df = pd.DataFrame([features])

        df = self.preprocessor.transform(df)

        needed = self.feature_names if self.feature_names else list(features.keys())
        for col in needed:
            if col not in df.columns:
                df[col] = 0
        df = df[needed]

        pred = int(self.model.predict(df)[0])
        proba = float(self.model.predict_proba(df)[0, 1])

        if proba < 0.3:
            risk = "Low"
        elif proba < 0.6:
            risk = "Moderate"
        else:
            risk = "High"

        return {
            "prediction": pred,
            "probability": round(proba, 4),
            "risk_level": risk,
        }

    def predict_batch(self, records: List[Dict[str, float]]) -> List[Dict[str, Any]]:
        """Run inference on a batch of patients."""
        return [self.predict(r) for r in records]
