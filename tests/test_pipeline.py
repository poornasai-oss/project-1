"""Automated unit and integration tests for schema, training, and FastAPI."""

from fastapi.testclient import TestClient
from src.data.generate_sample_data import generate_churn_dataset
from src.data.validate_schema import validate_dataframe
from src.models.train import run_training
from src.serving.app import app


def test_schema_validation_passes_on_clean_data():
    df = generate_churn_dataset(n_samples=200)
    validated = validate_dataframe(df)
    assert len(validated) == 200


def test_training_pipeline_produces_valid_metrics():
    metrics = run_training()
    assert metrics["roc_auc"] > 0.65
    assert 0.0 <= metrics["brier_score"] <= 0.30


def test_fastapi_predict_endpoint():
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200

    sample_payload = {
        "customer_id": "CUST_000999",
        "tenure_months": 4,
        "plan_tier": "Basic",
        "contract_type": "Month-to-Month",
        "payment_method": "Manual Invoice",
        "rolling_3m_spend_avg": 29.0,
        "spend_velocity_ratio": 0.85,
        "late_payment_count_90d": 2,
        "usage_decay_14d_vs_60d": 0.45,
        "days_since_last_login": 22,
        "unresolved_ticket_count": 2,
        "avg_csat_90d": 2.4,
    }
    resp = client.post("/predict", json=sample_payload)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert len(body["top_drivers"]) >= 1
