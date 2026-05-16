# Heart Disease Prediction System

A production-quality machine learning pipeline for predicting cardiovascular disease risk using the Cardio Train dataset (~70,000 patients).

## Project Structure

```
heart-disease-prediction/
├── dataset/              # Raw training data
├── notebooks/            # Jupyter notebooks for experimentation
├── models/               # Serialized trained models
├── reports/              # EDA plots, evaluation reports, SHAP explanations
├── training/             # Modular ML pipeline code
│   ├── config.py         # All hyperparameters, paths, and settings
│   ├── data_loader.py    # Data ingestion with validation
│   ├── preprocessor.py   # Cleaning, feature engineering, scaling
│   ├── eda.py            # Exploratory data analysis visualizations
│   ├── model_trainer.py  # Cross-validated training + hyperparameter tuning
│   ├── evaluator.py      # Comprehensive model evaluation
│   ├── explainer.py      # SHAP model interpretability
│   └── pipeline.py       # End-to-end pipeline orchestrator
├── backend/              # FastAPI inference API
│   ├── app.py            # REST API endpoints
│   ├── model_loader.py   # Model deserialization and inference
│   └── schemas.py        # Pydantic request/response validation
├── run_pipeline.py       # Main entry point
└── requirements.txt      # Python dependencies
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Training Pipeline

```bash
python run_pipeline.py
```

This will:
- Load and preprocess the dataset (handle missing values, remove duplicates, clip outliers, engineer features)
- Generate EDA visualizations (histograms, correlation heatmap, count plots, boxplots)
- Train and tune 5 models (Logistic Regression, Decision Tree, Random Forest, XGBoost, SVM)
- Evaluate all models and select the best one based on recall
- Generate SHAP explanations for interpretability
- Save the best model to `models/best_model.pkl`

### 3. Start the API Server

```bash
uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000
```

### 4. Make Predictions

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "gender": 1, "height": 165, "weight": 70,
    "ap_hi": 120, "ap_lo": 80,
    "cholesterol": 1, "gluc": 1,
    "smoke": 0, "alco": 0, "active": 1,
    "age_years": 45
  }'
```

## API Endpoints

| Method | Endpoint            | Description                          |
|--------|---------------------|--------------------------------------|
| GET    | `/health`           | API health check & model status      |
| GET    | `/features`         | List required features with docs     |
| POST   | `/predict`          | Single patient prediction            |
| POST   | `/predict/batch`    | Batch prediction (up to 100)         |

## Models Compared

| Model                 | Tuning Strategy      |
|-----------------------|----------------------|
| Logistic Regression   | C, solver, class_weight |
| Decision Tree         | max_depth, min_samples_split, criterion |
| Random Forest         | n_estimators, max_depth, max_features |
| XGBoost               | n_estimators, max_depth, learning_rate, subsample |
| SVM                   | C, gamma, kernel     |

## Why Recall is the Primary Metric

In medical diagnosis, **recall (sensitivity)** measures the proportion of actual positive cases correctly identified:

- A **false negative** means telling a sick patient they are healthy — they won't seek treatment and their condition worsens.
- A **false positive** can be identified by follow-up tests at relatively low cost.
- Therefore, **minimizing false negatives** is prioritized over minimizing false positives.

The model with the highest recall (while maintaining reasonable precision) is selected as the best model.

## Feature Engineering

| Feature            | Description                                   | Clinical Relevance                  |
|--------------------|-----------------------------------------------|-------------------------------------|
| `bmi`              | weight(kg) / height(m)^2                      | Obesity is a major CVD risk factor  |
| `age_years`        | Converted from days to years                  | Interpretability                    |
| `pulse_pressure`   | systolic - diastolic BP                        | Independent CVD mortality predictor |
| `mean_arterial_pressure` | diastolic + 1/3 × pulse pressure        | Average BP over cardiac cycle       |

## Explainability with SHAP

SHAP (SHapley Additive exPlanations) provides:
- **Global interpretability**: Which features matter most across all patients?
- **Local interpretability**: Why was *this specific patient* predicted at risk?
- **Direction of impact**: Does higher BMI increase or decrease risk?

Outputs are saved to `reports/shap_summary.png`, `reports/shap_bar.png`, and `reports/shap_waterfall_instance_*.png`.

## Preprocessing Steps

1. Duplicate removal
2. Missing value detection (median imputation if >1%)
3. Domain-knowledge clipping (physiologically impossible BP, height, weight)
4. IQR-based outlier removal on continuous features
5. Remove rows where diastolic > systolic BP
6. Age conversion: days → years
7. Feature engineering: BMI, Pulse Pressure, MAP
8. Feature scaling (StandardScaler)

## Deployment Suggestions

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Docker Compose

```yaml
version: '3.8'
services:
  api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models
```

### Production Considerations

- **Model versioning**: Store model artifacts with version tags (e.g., `model_v1.0.pkl`)
- **Monitoring**: Track prediction drift with tools like Evidently AI or WhyLabs
- **CI/CD**: Use GitHub Actions to retrain and redeploy on data updates
- **Load testing**: Use Locust or k6 to benchmark API performance
- **A/B testing**: Deploy multiple model versions and compare in production
- **Authentication**: Add API keys or JWT auth before production deployment
