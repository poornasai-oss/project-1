"""Unit and integration tests for the churn prediction pipeline."""

import numpy as np
import pandas as pd
import pytest

from src.model_pipeline import (
    DataValidationError,
    ModelConfig,
    save_model_bundle,
    train_and_evaluate,
    validate_dataset,
)
from src.sample_data import make_synthetic_churn_df


def test_validation_rejects_missing_columns() -> None:
    """Ensure DataValidationError triggers when required columns are missing."""
    bad_df = pd.DataFrame({"tenure_months": [12, 24], "churn": [0, 1]})
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_dataset(bad_df)


def test_validation_rejects_negative_values() -> None:
    """Ensure negative tenure values are caught before training."""
    df = make_synthetic_churn_df(50)
    df.loc[0, "tenure_months"] = -5.0
    with pytest.raises(DataValidationError, match="cannot contain negative values"):
        validate_dataset(df)


def test_end_to_end_training_and_reproducibility(tmp_path) -> None:
    """Verify accuracy, determinism, unseen category handling, and saving."""
    df = make_synthetic_churn_df(n_rows=400, seed=42)
    cfg = ModelConfig(n_estimators=100, max_depth=8, cv_folds=3, random_state=42)

    pipe_1, metrics_1 = train_and_evaluate(df, config=cfg, model_type="random_forest")
    pipe_2, metrics_2 = train_and_evaluate(df, config=cfg, model_type="random_forest")

    assert metrics_1["test_roc_auc"] > 0.75
    assert 0.0 <= metrics_1["test_pr_auc"] <= 1.0
    assert metrics_1["test_roc_auc"] == metrics_2["test_roc_auc"]

    unseen_sample = df.drop(columns=["churn"]).iloc[:3].copy()
    unseen_sample.loc[unseen_sample.index[0], "payment_method"] = "Crypto_Wallet_New"
    probs = pipe_1.predict_proba(unseen_sample)[:, 1]
    assert probs.shape == (3,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    saved_path = save_model_bundle(pipe_1, metrics_1, output_dir=tmp_path, version_tag="v1.0.0-test")
    assert saved_path.exists()
