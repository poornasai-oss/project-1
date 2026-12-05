# Tabular Data Preprocessing & Feature Engineering in Python

Messy data trips up plenty of good models. This **30–35 hour** practical track shows how to turn raw, imperfect public tables into clean, dependable inputs for machine learning using Python (`pandas`, `NumPy`, `scikit-learn`, `SciPy`, `seaborn`, `matplotlib`, and `category_encoders`).

## Repository Contents

- `README.md` — Project overview, workflow summary, and quick-start setup instructions.
- `Week_2_Data_Preprocessing_Feature_Engineering_Strategy.docx` — Full technical report covering methodology, Python library rationale, runnable code walkthroughs, and the 30–35 hour work schedule.
- `requirements.txt` — Pinned Python dependencies for reproducible execution.
- `src/pipeline_verification.py` — Complete 4-step preprocessing, feature engineering, cross-validation, and automated sanity-check script.

## Core Workflow

1. **Spotting Data Issues Early:** Audit public datasets for missingness, duplicates, schema violations, and skewness after locking away an 80/20 stratified train/test split.
2. **Cleaning Without Losing Signal:** Handle missing values according to why they occur (MCAR, MAR, MNAR), deduplicate records safely, and cap outliers via training-only percentiles (`np.clip`) and `IsolationForest`.
3. **Shaping & Scaling Features:** Engineer domain ratios (`debt_to_income`), log-transform skewed distributions (`np.log1p`), encode categoricals (`OrdinalEncoder`, `OneHotEncoder`), and scale numeric features (`RobustScaler`).
4. **Trimming the Fat:** Prune redundant or low-signal features via variance/correlation filters, mutual information (`SelectKBest`), RFECV, and PCA.
5. **Testing & Saving Your Pipeline:** Encapsulate all steps inside `ColumnTransformer` and `Pipeline`, validate with automated assertions and 5-fold stratified cross-validation, and serialize with `joblib`.

## Quick Start

```bash
pip install -r requirements.txt
python src/pipeline_verification.py
```
