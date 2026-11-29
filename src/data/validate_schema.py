"""Pandera schema contract enforcing data quality prior to training or scoring."""

import pandas as pd
import pandera as pa
from pandera import Check, Column, DataFrameSchema

CHURN_FEATURE_SCHEMA = DataFrameSchema(
    {
        "customer_id": Column(str, checks=Check.str_startswith("CUST_"), nullable=False),
        "tenure_months": Column(int, checks=Check.ge(0), nullable=False),
        "plan_tier": Column(str, checks=Check.isin(["Basic", "Pro", "Enterprise"]), nullable=False),
        "contract_type": Column(
            str, checks=Check.isin(["Month-to-Month", "Annual", "Two-Year"]), nullable=False
        ),
        "payment_method": Column(
            str,
            checks=Check.isin(["Credit Card", "ACH AutoPay", "Manual Invoice"]),
            nullable=False,
        ),
        "rolling_3m_spend_avg": Column(float, checks=Check.ge(0.0), nullable=False),
        "spend_velocity_ratio": Column(float, checks=Check.ge(0.0), nullable=False),
        "late_payment_count_90d": Column(int, checks=Check.ge(0), nullable=False),
        "usage_decay_14d_vs_60d": Column(float, checks=Check.ge(0.0), nullable=False),
        "days_since_last_login": Column(int, checks=Check.ge(0), nullable=False),
        "unresolved_ticket_count": Column(int, checks=Check.ge(0), nullable=False),
        "avg_csat_90d": Column(float, checks=Check.in_range(1.0, 5.0), nullable=True),
    },
    strict=False,
    coerce=True,
)


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validates incoming customer feature records against the Pandera contract."""
    return CHURN_FEATURE_SCHEMA.validate(df, lazy=True)


if __name__ == "__main__":
    raw_df = pd.read_csv("data/raw/customer_churn_snapshot.csv")
    validated = validate_dataframe(raw_df)
    print(f"Schema validation passed for {len(validated)} records.")
