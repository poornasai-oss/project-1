"""Core machine learning pipeline for customer churn prediction.

Handles input schema validation, leak-free feature preprocessing, baseline vs.
Random Forest model training, cross-validation, and model artifact packaging.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@dataclass(frozen=True)
class ModelConfig:
    """Configuration settings for splitting, preprocessing, and model training.

    Attributes:
        random_state: Fixed seed for reproducible splits and bootstrap sampling.
        test_size: Fraction of rows held out for final evaluation.
        n_estimators: Number of trees in the Random Forest ensemble.
        max_depth: Maximum depth allowed per decision tree.
        min_samples_leaf: Minimum samples required in each leaf node.
        cv_folds: Number of stratified folds used during cross-validation.
    """

    random_state: int = 42
    test_size: float = 0.20
    n_estimators: int = 200
    max_depth: int = 10
    min_samples_leaf: int = 4
    cv_folds: int = 5


NUMERIC_FEATURES: List[str] = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets_30d",
    "avg_weekly_logins",
]

CATEGORICAL_FEATURES: List[str] = [
    "contract_type",
    "payment_method",
    "internet_service",
]

TARGET_COLUMN: str = "churn"


class DataValidationError(ValueError):
    """Raised when an input DataFrame fails schema or sanity checks."""


def validate_dataset(df: pd.DataFrame, require_target: bool = True) -> None:
    """Verify that the input DataFrame has valid columns, ranges, and labels.

    Args:
        df: Raw customer dataset.
        require_target: Set False when validating unlabeled inference batches.

    Raises:
        DataValidationError: If the DataFrame is empty, missing columns,
            contains impossible negative numbers, or lacks binary target classes.
    """
    if df is None or df.empty:
        raise DataValidationError("Input dataset is empty or None.")

    expected_cols = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    if require_target:
        expected_cols.add(TARGET_COLUMN)

    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise DataValidationError(f"Missing required columns: {sorted(missing_cols)}")

    if (df["tenure_months"].dropna() < 0).any():
        raise DataValidationError("Column 'tenure_months' cannot contain negative values.")
    if (df["monthly_charges"].dropna() < 0).any():
        raise DataValidationError("Column 'monthly_charges' cannot contain negative values.")

    if require_target:
        unique_targets = set(df[TARGET_COLUMN].dropna().unique())
        if not unique_targets.issubset({0, 1}) or len(unique_targets) < 2:
            raise DataValidationError(
                f"Target '{TARGET_COLUMN}' must contain both classes {{0, 1}}; got {unique_targets}."
            )


def build_preprocessor() -> ColumnTransformer:
    """Build a leak-free ColumnTransformer for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_model_pipeline(model_type: str, config: ModelConfig) -> Pipeline:
    """Assemble a full preprocessing + classifier scikit-learn Pipeline."""
    preprocessor = build_preprocessor()

    if model_type == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            min_samples_leaf=config.min_samples_leaf,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=config.random_state,
        )
    elif model_type == "logistic_regression":
        estimator = LogisticRegression(
            C=1.0,
            penalty="l2",
            solver="lbfgs",
            max_iter=1000,
            class_weight="balanced",
            random_state=config.random_state,
        )
    else:
        raise ValueError(
            f"Unsupported model_type '{model_type}'. Use 'random_forest' or 'logistic_regression'."
        )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )


def train_and_evaluate(
    df: pd.DataFrame,
    config: ModelConfig | None = None,
    model_type: str = "random_forest",
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Validate data, run stratified CV, fit the model, and score the test split."""
    cfg = config or ModelConfig()
    validate_dataset(df, require_target=True)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.test_size,
        stratify=y,
        random_state=cfg.random_state,
    )
    logger.info("Dataset split complete: train=%d rows, test=%d rows", len(X_train), len(X_test))

    pipeline = build_model_pipeline(model_type=model_type, config=cfg)

    skf = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)
    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=skf,
        scoring=["roc_auc", "average_precision", "f1"],
        n_jobs=-1,
    )

    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)

    metrics: Dict[str, Any] = {
        "model_type": model_type,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg),
        "cv_roc_auc_mean": round(float(np.mean(cv_results["test_roc_auc"])), 4),
        "cv_roc_auc_std": round(float(np.std(cv_results["test_roc_auc"])), 4),
        "cv_pr_auc_mean": round(float(np.mean(cv_results["test_average_precision"])), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }

    classifier = pipeline.named_steps["classifier"]
    if hasattr(classifier, "feature_importances_"):
        feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
        importances = sorted(
            zip(feature_names, classifier.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
        metrics["top_features"] = [
            {"feature": name, "importance": round(float(val), 4)}
            for name, val in importances[:8]
        ]

    logger.info(
        "Finished %s | Test ROC-AUC=%.4f | Test PR-AUC=%.4f | Recall=%.4f",
        model_type,
        metrics["test_roc_auc"],
        metrics["test_pr_auc"],
        metrics["test_recall"],
    )
    return pipeline, metrics


def save_model_bundle(
    pipeline: Pipeline,
    metrics: Dict[str, Any],
    output_dir: Path,
    version_tag: str = "v1.0.0",
) -> Path:
    """Save the trained pipeline to disk alongside a SHA-256 verified JSON manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"churn_rf_{version_tag}.joblib"
    manifest_path = output_dir / f"churn_rf_{version_tag}_manifest.json"

    joblib.dump(pipeline, model_path, compress=3)

    sha256_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    manifest = {
        "version": version_tag,
        "artifact_filename": model_path.name,
        "sha256": sha256_hash,
        "metrics": metrics,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Saved model bundle to %s (SHA-256: %s...)", model_path, sha256_hash[:12])
    return model_path
