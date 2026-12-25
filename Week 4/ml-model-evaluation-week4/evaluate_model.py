import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, ConfusionMatrixDisplay,
    RocCurveDisplay, PrecisionRecallDisplay
)


def main():
    # 1. Create a sample imbalanced classification dataset
    X, y = make_classification(
        n_samples=2000, n_features=20, n_informative=10,
        weights=[0.85, 0.15], random_state=42
    )

    # 2. Lock away a test set until the very end
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    # 3. Wrap scaling and modeling in a Pipeline to prevent leakage
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42))
    ])

    # 4. Run Stratified 5-Fold CV across multiple metrics
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        'acc': 'accuracy',
        'prec': 'precision',
        'rec': 'recall',
        'f1': 'f1',
        'roc_auc': 'roc_auc'
    }

    cv_results = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
    print("=== Stratified 5-Fold CV Results (Mean ± Std) ===")
    for key in scoring:
        scores = cv_results[f'test_{key}']
        print(f"{key.upper():>8}: {scores.mean():.4f} ± {scores.std():.4f}")

    # 5. Train on full training data and check the untouched test set
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    print("\n=== Held-Out Test Classification Report ===")
    print(classification_report(y_test, y_pred, digits=4))

    # 6. Plot diagnostic visuals side by side
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=axes[0], cmap='Blues')
    axes[0].set_title('Confusion Matrix')
    RocCurveDisplay.from_estimator(pipeline, X_test, y_test, ax=axes[1])
    axes[1].set_title('ROC Curve')
    PrecisionRecallDisplay.from_estimator(pipeline, X_test, y_test, ax=axes[2])
    axes[2].set_title('Precision-Recall Curve')
    plt.tight_layout()
    plt.savefig('diagnostics_output.png', dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
