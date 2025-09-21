def calculate_roi(df, contract_type, reduction_pct, campaign_cost):
    """
    Estimate ROI from a churn reduction campaign.
    """
    seg_df = df[df['contract'] == contract_type]
    churned = seg_df[seg_df['churn'] == 1]
    recovered = int(len(churned) * (reduction_pct / 100))
    avg_revenue = churned['monthlycharges'].mean()
    savings = recovered * avg_revenue
    roi = (savings - campaign_cost) / campaign_cost if campaign_cost > 0 else 0
    return {
        "customers": recovered,
        "savings": savings,
        "roi": roi
    }
