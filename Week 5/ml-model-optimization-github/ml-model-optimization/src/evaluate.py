"""Evaluate the tuned pipeline once on the locked holdout test set."""
import json
import yaml
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report

from data import load_data
from model import build_pipeline


def main():
    with open("configs/search_space.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["experiment"]["seed"]
    X_train, X_test, y_train, y_test = load_data(
        test_size=cfg["experiment"]["test_size"], seed=seed
    )

    try:
        with open("best_params.json", "r") as f:
            best_params = json.load(f)
    except FileNotFoundError:
        print("best_params.json not found. Run src/tune.py first; using defaults.")
        best_params = {}

    clf = build_pipeline(best_params, seed=seed)
    clf.fit(X_train, y_train)

    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = clf.predict(X_test)

    print(f"Holdout ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
    print(f"Holdout PR-AUC:  {average_precision_score(y_test, y_prob):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
