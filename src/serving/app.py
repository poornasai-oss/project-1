"""FastAPI real-time inference microservice for churn scoring & retention routing."""

import os
from typing import List, Literal
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.explain import get_top_risk_drivers
from src.models.train import load_config, run_training

app = FastAPI(
    title="Customer Churn & Retention Scoring API",
    version="1.0.0",
    description="Real-time calibrated churn probability and driver service.",
)

CFG = load_config()
PIPELINE_PATH = CFG["artifacts"]["pipeline_path"]


def _load_or_train_model():
    if not os.path.exists(PIPELINE_PATH):
        run_training()
    return joblib.load(PIPELINE_PATH)


MODEL = _load_or_train_model()


class CustomerFeatures(BaseModel):
    customer_id: str = Field(..., examples=["CUST_000101"])
    tenure_months: int = Field(..., ge=0, examples=[8])
    plan_tier: Literal["Basic", "Pro", "Enterprise"] = "Pro"
    contract_type: Literal["Month-to-Month", "Annual", "Two-Year"] = "Month-to-Month"
    payment_method: Literal["Credit Card", "ACH AutoPay", "Manual Invoice"] = "Credit Card"
    rolling_3m_spend_avg: float = Field(..., ge=0.0, examples=[79.0])
    spend_velocity_ratio: float = Field(..., ge=0.0, examples=[0.95])
    late_payment_count_90d: int = Field(..., ge=0, examples=[1])
    usage_decay_14d_vs_60d: float = Field(..., ge=0.0, examples=[0.62])
    days_since_last_login: int = Field(..., ge=0, examples=[18])
    unresolved_ticket_count: int = Field(..., ge=0, examples=[1])
    avg_csat_90d: float = Field(..., ge=1.0, le=5.0, examples=[2.8])


class PredictionResponse(BaseModel):
    customer_id: str
    churn_probability: float
    risk_tier: str
    recommended_action: str
    top_drivers: List[str]


@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": MODEL is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(payload: CustomerFeatures):
    try:
        df = pd.DataFrame([payload.model_dump()])
        prob = float(MODEL.predict_proba(df)[0, 1])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    high_thresh = CFG["serving"]["high_risk_threshold"]
    lost_thresh = CFG["serving"]["lost_cause_threshold"]

    if prob >= lost_thresh:
        tier = "Critical (Lost-Cause Cap)"
        action = "CSM manual outreach — hold automated discount"
    elif prob >= high_thresh:
        tier = "High Risk"
        action = "Trigger targeted retention offer + proactive support check-in"
    else:
        tier = "Low / Moderate Risk"
        action = "Standard lifecycle nurture"

    drivers = get_top_risk_drivers(df.iloc[0])
    return PredictionResponse(
        customer_id=payload.customer_id,
        churn_probability=round(prob, 4),
        risk_tier=tier,
        recommended_action=action,
        top_drivers=drivers,
    )
