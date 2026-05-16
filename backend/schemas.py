# =============================================================================
# Pydantic Schemas — Request/Response Validation
# =============================================================================
# Ensures API inputs are validated before hitting the model.

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class PatientFeatures(BaseModel):
    """Feature input for a single patient prediction."""

    gender: int = Field(..., ge=1, le=2, description="Gender: 1=female, 2=male")
    height: float = Field(..., ge=100, le=225, description="Height in cm")
    weight: float = Field(..., ge=30, le=250, description="Weight in kg")
    ap_hi: float = Field(..., ge=60, le=250, description="Systolic blood pressure")
    ap_lo: float = Field(..., ge=40, le=200, description="Diastolic blood pressure")
    cholesterol: int = Field(..., ge=1, le=3, description="1=normal, 2=above normal, 3=well above")
    gluc: int = Field(..., ge=1, le=3, description="1=normal, 2=above normal, 3=well above")
    smoke: int = Field(..., ge=0, le=1, description="Smoking: 0=no, 1=yes")
    alco: int = Field(..., ge=0, le=1, description="Alcohol intake: 0=no, 1=yes")
    active: int = Field(..., ge=0, le=1, description="Physical activity: 0=no, 1=yes")
    age_years: float = Field(..., ge=29, le=65, description="Age in years")

    @field_validator("ap_lo")
    @classmethod
    def diastolic_lt_systolic(cls, v, info):
        data = info.data
        if "ap_hi" in data and v > data["ap_hi"]:
            raise ValueError("Diastolic BP must be <= Systolic BP")
        return v


class PredictionResponse(BaseModel):
    """Prediction result for one patient."""

    prediction: int = Field(..., description="0 = No disease, 1 = Disease detected")
    probability: float = Field(..., ge=0.0, le=1.0, description="Probability of disease")
    risk_level: str = Field(..., description="Low | Moderate | High")


class BatchPredictionRequest(BaseModel):
    """Batch inference input."""

    patients: List[PatientFeatures] = Field(..., min_length=1, max_length=100)


class BatchPredictionResponse(BaseModel):
    """Batch inference output."""

    predictions: List[PredictionResponse]
    total_patients: int
    high_risk_count: int


class HealthResponse(BaseModel):
    """API health check response."""

    status: str = "healthy"
    model_loaded: bool
    model_path: str
