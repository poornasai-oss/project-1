"""Trains, calibrates, evaluates, and serializes the churn prediction pipeline."""

import json
import os
import joblib
import pandas as pd
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data.generate_sample_data import generate_churn_dataset
from src.data.validate_schema import validate_dataframe
from src.features.build_features import build_preprocessor


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_training(config_path: str = "configs/config.yaml") -> dict:
    cfg = load_config(config_path)
    raw_path = cfg["data"]["raw_path"]

    if not os.path.exists(raw_path):
        os.makedirs(os.path.dirname(raw_path), exist_ok=True)
        generate_churn_dataset().to_csv(raw_path, index=False)

    df = validate_dataframe(pd.read_csv(raw_path))
    target_col = cfg["data"]["target_col"]
    num_cols = cfg["features"]["numeric"]
    cat_cols = cfg["features"]["categorical"]

    X = df[num_cols + cat_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg["data"]["test_size"],
        stratify=y,
        random_state=cfg["project"]["random_state"],
    )

    preprocessor = build_preprocessor(num_cols, cat_cols)
    base_clf = XGBClassifier(
        random_state=cfg["project"]["random_state"],
        **cfg["model"]["xgb_params"],
    )

    raw_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", base_clf),
        ]
    )

    calibrated_pipeline = CalibratedClassifierCV(
        estimator=raw_pipeline,
        method=cfg["model"]["calibration_method"],
        cv=3,
    )
    calibrated_pipeline.fit(X_train, y_train)

    y_prob = calibrated_pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_test, y_prob)), 4),
        "test_samples": int(len(y_test)),
    }

    os.makedirs(cfg["artifacts"]["model_dir"], exist_ok=True)
    joblib.dump(calibrated_pipeline, cfg["artifacts"]["pipeline_path"])
    with open(cfg["artifacts"]["metrics_path"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete. Evaluation metrics:", metrics)
    return metrics


if __name__ == "__main__":
    run_training()
