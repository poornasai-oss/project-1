"""Command-line entrypoint to run baseline and Random Forest training."""

from pathlib import Path

from src.model_pipeline import ModelConfig, save_model_bundle, train_and_evaluate
from src.sample_data import make_synthetic_churn_df


def main() -> None:
    df = make_synthetic_churn_df(n_rows=2500, seed=42)
    config = ModelConfig()

    print("--- Training Baseline Logistic Regression ---")
    _, lr_metrics = train_and_evaluate(df, config=config, model_type="logistic_regression")
    print(f"Baseline ROC-AUC: {lr_metrics['test_roc_auc']} | PR-AUC: {lr_metrics['test_pr_auc']}")

    print("\n--- Training Random Forest Classifier ---")
    rf_pipeline, rf_metrics = train_and_evaluate(df, config=config, model_type="random_forest")
    print(f"Random Forest ROC-AUC: {rf_metrics['test_roc_auc']} | PR-AUC: {rf_metrics['test_pr_auc']}")

    save_model_bundle(rf_pipeline, rf_metrics, output_dir=Path("artifacts"), version_tag="v1.0.0")


if __name__ == "__main__":
    main()
