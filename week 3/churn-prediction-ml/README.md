# Customer Churn Prediction Pipeline (Week 3 Implementation)

End-to-end supervised machine learning pipeline comparing a **Random Forest Classifier** against an **L2-regularized Logistic Regression** baseline for predicting subscription customer churn.

## Project Structure

```text
churn-prediction-ml/
├── configs/
│   └── experiment_v1.yaml       # Experiment configuration & hyperparameters
├── src/
│   ├── __init__.py
│   ├── model_pipeline.py        # Schema validation, ColumnTransformer, training & serialization
│   ├── sample_data.py           # Synthetic customer churn data generator
│   └── train.py                 # CLI training & evaluation entrypoint
├── tests/
│   └── test_pipeline.py         # Pytest unit & integration tests
├── artifacts/                   # Versioned model bundles & JSON manifests
├── requirements.txt             # Pinned Python dependencies
└── README.md
```

## Quickstart

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # On Windows: .venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the training pipeline:**
   ```bash
   python -m src.train
   ```

4. **Run automated tests:**
   ```bash
   pytest -v
   ```
