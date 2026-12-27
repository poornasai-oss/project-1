# ML Model Optimization & Hyperparameter Tuning Plan

A practical, reproducible blueprint for optimizing machine learning models using open-source Python libraries (`scikit-learn`, `XGBoost`, `Hyperopt`, `Optuna`, and `MLflow`).

## Repository Structure

```text
ml-model-optimization/
├── configs/
│   └── search_space.yaml       # Hyperparameter search spaces and experiment settings
├── src/
│   ├── data.py                 # Dataset loading and stratified train/test splitting
│   ├── model.py                # Leak-free scikit-learn Pipeline builder
│   ├── tune.py                 # Hyperopt (TPE) Bayesian optimization runner
│   └── evaluate.py             # Final evaluation and diagnostics script
├── reports/
│   └── ML_Model_Optimization_Plan.docx  # (Optional) Place your generated report here
├── requirements.txt            # Pinned Python dependencies
├── .gitignore                  # Files ignored by Git
└── README.md                   # Project documentation
```

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run hyperparameter tuning (Hyperopt TPE):**
   ```bash
   python src/tune.py
   ```

3. **Evaluate the best configuration on the holdout test set:**
   ```bash
   python src/evaluate.py
   ```

## Reproducibility Controls
- **Fixed Seeds:** `SEED = 42` across splits, estimators, and samplers.
- **Leak-Free Pipelines:** Imputation and scaling are encapsulated inside `sklearn.pipeline.Pipeline` so transforms fit only on training folds.
- **Holdout Isolation:** The 20% test set is untouched during tuning and used only once for final evaluation.
