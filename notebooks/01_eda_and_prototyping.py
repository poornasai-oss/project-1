# %% [markdown]
# # Phase 2: Exploratory Data Analysis & Leakage Verification
# Run this script in VS Code / Jupyter to inspect synthetic cohort distributions.

# %%
import pandas as pd
from src.data.generate_sample_data import generate_churn_dataset
from src.data.validate_schema import validate_dataframe

df = validate_dataframe(generate_churn_dataset(n_samples=2000))
print(df.groupby("contract_type")["churned_30d"].agg(["count", "mean"]))
