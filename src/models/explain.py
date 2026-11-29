"""Local feature driver extraction for retention outreach explanations."""

import pandas as pd


def get_top_risk_drivers(record: pd.Series) -> list[str]:
    """Returns human-readable top churn risk drivers for a single customer."""
    drivers = []
    if record.get("contract_type") == "Month-to-Month":
        drivers.append("Month-to-month contract flexibility")
    if record.get("usage_decay_14d_vs_60d", 1.0) < 0.75:
        drivers.append("Sharp 14-day product usage drop")
    if record.get("unresolved_ticket_count", 0) >= 1:
        drivers.append("Open unresolved support ticket(s)")
    if record.get("late_payment_count_90d", 0) >= 1:
        drivers.append("Recent late billing payment(s)")
    if record.get("avg_csat_90d", 5.0) < 3.2:
        drivers.append("Low recent support CSAT score")
    if record.get("days_since_last_login", 0) > 14:
        drivers.append("Inactivity exceeding 14 days")

    return drivers[:3] if drivers else ["Baseline account tenure & usage profile"]
