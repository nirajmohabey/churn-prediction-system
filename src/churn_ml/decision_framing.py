"""
Illustrative retention scenarios — no dollar claims unless *you* supply unit economics.

All outputs are deterministic functions of user inputs and observed segment churn rate.
"""


def expected_saved_accounts(
    segment_size: int,
    churn_rate: float,
    fraction_of_churn_prevented: float,
) -> float:
    """
    segment_size: number of accounts in the segment
    churn_rate: historical or modeled fraction who churn in the horizon (0..1)
    fraction_of_churn_prevented: share of would-be churners retained (0..1), a planning assumption
    """
    if segment_size < 0 or churn_rate < 0 or churn_rate > 1 or fraction_of_churn_prevented < 0 or fraction_of_churn_prevented > 1:
        raise ValueError("Inputs must be in valid ranges.")
    return segment_size * churn_rate * fraction_of_churn_prevented


def value_if_prevented(
    saved_accounts: float,
    margin_per_account_per_month: float,
    months: int = 1,
) -> float:
    """margin_per_account_per_month must be supplied by the business (e.g. contribution margin)."""
    return saved_accounts * float(margin_per_account_per_month) * int(months)


def net_vs_cost(gross_value: float, fixed_campaign_cost: float) -> float:
    return gross_value - fixed_campaign_cost
