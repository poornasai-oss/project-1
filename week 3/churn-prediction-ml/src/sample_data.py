"""Synthetic customer churn data generator for local testing and demos."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_churn_df(n_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic customer dataset with known churn drivers."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, size=n_rows)
    monthly = rng.uniform(25.0, 120.0, size=n_rows)
    tickets = rng.poisson(lam=1.8, size=n_rows)
    logins = rng.uniform(0.5, 14.0, size=n_rows)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], size=n_rows, p=[0.55, 0.25, 0.20]
    )
    payment = rng.choice(["Electronic check", "Credit card", "Bank transfer"], size=n_rows)
    internet = rng.choice(["Fiber optic", "DSL", "No"], size=n_rows)

    logit = (
        -1.2
        - 0.03 * tenure
        + 0.015 * monthly
        + 0.45 * tickets
        + np.where(contract == "Month-to-month", 1.1, -0.6)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = rng.binomial(1, prob)

    df = pd.DataFrame(
        {
            "tenure_months": tenure.astype(float),
            "monthly_charges": monthly,
            "total_charges": tenure * monthly,
            "support_tickets_30d": tickets.astype(float),
            "avg_weekly_logins": logins,
            "contract_type": contract,
            "payment_method": payment,
            "internet_service": internet,
            "churn": churn,
        }
    )
    df.loc[df.sample(frac=0.05, random_state=seed).index, "monthly_charges"] = np.nan
    df.loc[df.sample(frac=0.05, random_state=seed + 1).index, "payment_method"] = None
    return df
