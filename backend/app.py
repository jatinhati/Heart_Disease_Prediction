# =============================================================================
# FastAPI Backend — Heart Disease Prediction API
# =============================================================================
# Production-ready REST API for model inference.
#
# Endpoints:
#   GET  /health       — Health check
#   POST /predict      — Single patient prediction
#   POST /predict/batch — Batch prediction (up to 100 patients)
#   GET  /features     — List expected feature names + descriptions
#
# Run with:
#   uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000

import logging
from pathlib import Path
from typing import Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.model_loader import InferenceModel
from backend.schemas import (
    PatientFeatures,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
)

from training.config import MODELS_DIR

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# App Initialization
# ------------------------------------------------------------------

app = FastAPI(
    title="Heart Disease Prediction API",
    description="ML-powered cardiovascular disease risk assessment",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------
# Model Loading
# ------------------------------------------------------------------

MODEL_PATH = MODELS_DIR / "best_model.pkl"

if not MODEL_PATH.exists():
    logger.warning("No trained model found at %s", MODEL_PATH)
    logger.warning("Run the training pipeline first: python run_pipeline.py")
    inference_model = None
else:
    inference_model = InferenceModel(str(MODEL_PATH))


# ------------------------------------------------------------------
# Feature descriptions for the /features endpoint
# ------------------------------------------------------------------

FEATURE_INFO: Dict[str, str] = {
    "gender": "Gender (1=female, 2=male)",
    "height": "Height in centimeters (100-225)",
    "weight": "Weight in kilograms (30-250)",
    "ap_hi": "Systolic blood pressure (60-250 mmHg)",
    "ap_lo": "Diastolic blood pressure (40-200 mmHg)",
    "cholesterol": "Cholesterol level (1=normal, 2=above normal, 3=well above)",
    "gluc": "Glucose level (1=normal, 2=above normal, 3=well above)",
    "smoke": "Smoking status (0=non-smoker, 1=smoker)",
    "alco": "Alcohol consumption (0=no, 1=yes)",
    "active": "Physical activity (0=no, 1=yes)",
    "age_years": "Age in years (29-65)",
}


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health_check():
    """API health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=inference_model is not None,
        model_path=str(MODEL_PATH),
    )


@app.get("/features")
def list_features():
    """Return list of required features and their descriptions."""
    return {"features": FEATURE_INFO, "count": len(FEATURE_INFO)}


@app.post("/predict", response_model=PredictionResponse)
def predict_single(patient: PatientFeatures):
    """Predict cardiovascular disease risk for a single patient."""
    if inference_model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run the training pipeline first.",
        )

    try:
        features = patient.model_dump()
        result = inference_model.predict(features)
        return PredictionResponse(**result)
    except Exception as e:
        logger.error("Prediction failed: %s", str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest):
    """Predict cardiovascular disease risk for multiple patients."""
    if inference_model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run the training pipeline first.",
        )

    try:
        results = []
        for patient in request.patients:
            result = inference_model.predict(patient.model_dump())
            results.append(PredictionResponse(**result))

        high_risk = sum(1 for r in results if r.risk_level == "High")

        return BatchPredictionResponse(
            predictions=results,
            total_patients=len(results),
            high_risk_count=high_risk,
        )
    except Exception as e:
        logger.error("Batch prediction failed: %s", str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")
