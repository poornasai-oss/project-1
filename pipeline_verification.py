"""
End-to-End Leakage-Safe Data Preprocessing & Feature Engineering Verification Script
Week 2 Deliverable — Tabular Machine Learning Pipeline
"""

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler


def build_sample_dataset(seed: int = 42, n: int = 1000) -> pd.DataFrame:
    """Create a realistic public-style credit dataset with injected quality defects."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(21, 70, size=n).astype(float),
        "annual_income": np.round(rng.lognormal(mean=10.8, sigma=0.65, size=n), 2),
        "total_debt": np.round(rng.lognormal(mean=9.4, sigma=0.85, size=n), 2),
        "education": rng.choice(
            ["HighSchool", "Bachelors", "Masters", "PhD"],
            size=n,
            p=[0.35, 0.40, 0.20, 0.05],
        ),
        "employment_sector": rng.choice(
            ["Tech", "Finance", "Healthcare", "Retail", "RareNiche"],
            size=n,
            p=[0.30, 0.25, 0.25, 0.19, 0.01],
        ),
        "default_flag": rng.choice([0, 1], size=n, p=[0.82, 0.18]),
    })

    # Inject missing values, an extreme outlier, and 5 exact duplicates
    df.loc[rng.choice(n, 60, replace=False), "annual_income"] = np.nan
    df.loc[rng.choice(n, 35, replace=False), "education"] = np.nan
    df.loc[0, "annual_income"] = 9_500_000.0
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)
    return df


def audit_dataframe(data: pd.DataFrame) -> pd.DataFrame:
    """Generate a compact data quality report covering types, missingness, cardinality, and skew."""
    num_cols = data.select_dtypes(include=[np.number]).columns
    report = pd.DataFrame({
        "dtype": data.dtypes,
        "missing_pct": (data.isna().mean() * 100).round(2),
        "n_unique": data.nunique(),
        "skewness": [
            round(skew(data[c].dropna()), 2) if c in num_cols else np.nan
            for c in data.columns
        ],
    })
    print(f"Shape: {data.shape} | Exact Duplicates: {data.duplicated().sum()}")
    return report


class DomainFeatureCleaner(BaseEstimator, TransformerMixin):
    """Leakage-safe custom transformer for Winsorization, missing flags, and domain ratios."""

    def __init__(self, lower_q: float = 0.01, upper_q: float = 0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X: pd.DataFrame, y=None):
        X_df = X.copy()
        self.bounds_ = {}
        for col in ["annual_income", "total_debt"]:
            low = np.nanquantile(X_df[col], self.lower_q)
            high = np.nanquantile(X_df[col], self.upper_q)
            self.bounds_[col] = (low, high)
        self.income_median_ = np.nanmedian(X_df["annual_income"])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_df = X.copy()
        # Preserve missingness signal before imputation
        X_df["income_missing_flag"] = X_df["annual_income"].isna().astype(int)

        # Cap extreme values using training-only quantiles
        for col, (low, high) in self.bounds_.items():
            X_df[col] = np.clip(X_df[col], low, high)

        # Engineer domain ratios and log-transformed income
        temp_income = X_df["annual_income"].fillna(self.income_median_)
        X_df["debt_to_income"] = X_df["total_debt"] / (temp_income + 1.0)
        X_df["log_annual_income"] = np.log1p(temp_income)
        return X_df


def build_pipeline() -> Pipeline:
    """Assemble the complete preprocessing, feature selection, and classification pipeline."""
    num_features = ["age", "annual_income", "total_debt", "debt_to_income", "log_annual_income"]
    ord_features = ["education"]
    nom_features = ["employment_sector"]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])

    ord_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(categories=[["HighSchool", "Bachelors", "Masters", "PhD"]])),
    ])

    nom_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(min_frequency=0.02, handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_features),
            ("ord", ord_pipe, ord_features),
            ("nom", nom_pipe, nom_features),
            ("flag", "passthrough", ["income_missing_flag"]),
        ],
        verbose_feature_names_out=False,
    )

    return Pipeline([
        ("domain_clean", DomainFeatureCleaner(lower_q=0.01, upper_q=0.99)),
        ("preprocess", preprocessor),
        ("select", SelectKBest(score_func=mutual_info_classif, k=8)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])


def main():
    df = build_sample_dataset()
    print("=== Step 1: Data Quality Audit ===")
    print(audit_dataframe(df), "\n")

    # Deduplicate and split BEFORE fitting any transformations
    df_clean = df.drop_duplicates().reset_index(drop=True)
    X = df_clean.drop(columns=["default_flag"])
    y = df_clean["default_flag"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}\n")

    full_pipeline = build_pipeline()

    # Step 2-4: Fit transformations on training fold and run automated sanity checks
    X_tr_final = full_pipeline[:-1].fit_transform(X_train, y_train)
    X_te_final = full_pipeline[:-1].transform(X_test)

    assert not np.isnan(X_tr_final).any(), "Error: NaNs found in training output!"
    assert not np.isnan(X_te_final).any(), "Error: NaNs found in test output!"
    assert np.isfinite(X_tr_final).all(), "Error: Infinite values detected!"
    assert X_tr_final.shape[1] == X_te_final.shape[1], "Error: Train and test column counts differ!"

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    roc_scores = cross_val_score(full_pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
    print("=== Pipeline Verification Complete ===")
    print(f"Sanity checks passed! Selected feature shape: {X_tr_final.shape}")
    print(f"5-Fold CV ROC-AUC: {roc_scores.mean():.4f} (+/- {roc_scores.std():.4f})")


if __name__ == "__main__":
    main()
