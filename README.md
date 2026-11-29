# End-to-End Customer Churn & Retention ML Pipeline

A production-ready Python Machine Learning pipeline for predicting 30-day subscription customer churn, generating calibrated churn probabilities, surfacing local SHAP feature drivers, and serving predictions via both a FastAPI REST service and scheduled batch scoring.

## Project Structure

```text
churn-ml-pipeline/
├── .github/workflows/
│   └── ci.yml                  # Automated linting, type checking, and pytest CI
├── configs/
│   └── config.yaml             # Pipeline hyperparameters, thresholds, and paths
├── data/
│   └── raw/.gitkeep            # Local landing zone for raw CSV/Parquet snapshots
├── docs/
│   └── ML_Pipeline_Project_Plan_Week1-v2.docx  # Week 1 Project Strategy & Plan
├── notebooks/
│   └── 01_eda_and_prototyping.py
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── generate_sample_data.py  # Synthetic schema-matched dataset generator
│   │   └── validate_schema.py       # Pandera schema & data quality contracts
│   ├── features/
│   │   ├── __init__.py
│   │   └── build_features.py        # Leakage-free Scikit-Learn preprocessing pipeline
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train.py                 # Model training, calibration, & MLflow tracking
│   │   └── explain.py               # TreeSHAP local & global explainability
│   └── serving/
│       ├── __init__.py
│       └── app.py                   # FastAPI real-time inference microservice
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py             # Unit & integration tests for schema, features, & API
├── Dockerfile                       # Multi-stage production container
├── pyproject.toml                   # Tooling config (ruff, mypy, pytest)
└── requirements.txt                 # Pinned Python dependencies
```

## Quickstart

### 1. Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate Synthetic Data & Run Schema Validation
```bash
python -m src.data.generate_sample_data
python -m src.data.validate_schema
```

### 3. Train & Calibrate the Churn Model
```bash
python -m src.models.train
```

### 4. Start the Real-Time FastAPI Service
```bash
uvicorn src.serving.app:app --reload --port 8000
```
Visit `http://localhost:8000/docs` for interactive Swagger API documentation.

### 5. Run Tests
```bash
pytest -v
```
