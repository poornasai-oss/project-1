"""Generates a realistic synthetic Telecom/SaaS customer churn dataset."""

import os
import numpy as np
import pandas as pd


def generate_churn_dataset(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    customer_id = [f"CUST_{i:06d}" for i in range(1, n_samples + 1)]
    tenure_months = rng.integers(1, 72, size=n_samples)
    plan_tier = rng.choice(["Basic", "Pro", "Enterprise"], size=n_samples, p=[0.45, 0.40, 0.15])
    contract_type = rng.choice(
        ["Month-to-Month", "Annual", "Two-Year"], size=n_samples, p=[0.55, 0.30, 0.15]
    )
    payment_method = rng.choice(
        ["Credit Card", "ACH AutoPay", "Manual Invoice"], size=n_samples, p=[0.45, 0.35, 0.20]
    )

    base_spend = np.where(plan_tier == "Basic", 29.0, np.where(plan_tier == "Pro", 79.0, 249.0))
    rolling_3m_spend_avg = np.round(base_spend * rng.normal(1.0, 0.08, size=n_samples), 2)
    spend_velocity_ratio = np.round(rng.normal(1.0, 0.18, size=n_samples), 3)
    late_payment_count_90d = rng.poisson(0.35, size=n_samples)
    usage_decay_14d_vs_60d = np.round(np.clip(rng.normal(0.95, 0.28, size=n_samples), 0.05, 2.0), 3)
    days_since_last_login = rng.integers(0, 45, size=n_samples)
    unresolved_ticket_count = rng.poisson(0.25, size=n_samples)
    avg_csat_90d = np.round(np.clip(rng.normal(4.1, 0.75, size=n_samples), 1.0, 5.0), 2)

    # Latent log-odds model for realistic churn probability
    logit = (
        -2.2
        + 1.15 * (contract_type == "Month-to-Month").astype(float)
        - 0.025 * tenure_months
        + 0.55 * late_payment_count_90d
        - 1.35 * (usage_decay_14d_vs_60d - 1.0)
        + 0.04 * days_since_last_login
        + 0.75 * unresolved_ticket_count
        - 0.45 * (avg_csat_90d - 3.5)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churned_30d = rng.binomial(1, prob)

    return pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months,
            "plan_tier": plan_tier,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "rolling_3m_spend_avg": rolling_3m_spend_avg,
            "spend_velocity_ratio": spend_velocity_ratio,
            "late_payment_count_90d": late_payment_count_90d,
            "usage_decay_14d_vs_60d": usage_decay_14d_vs_60d,
            "days_since_last_login": days_since_last_login,
            "unresolved_ticket_count": unresolved_ticket_count,
            "avg_csat_90d": avg_csat_90d,
            "churned_30d": churned_30d,
        }
    )


if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    df = generate_churn_dataset()
    out_path = "data/raw/customer_churn_snapshot.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows (churn rate: {df['churned_30d'].mean():.2%}) -> {out_path}")
