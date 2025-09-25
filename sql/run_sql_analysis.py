#!/usr/bin/env python3
"""
SQL Analysis Runner for Churn Prediction System
===============================================

This script demonstrates how to run the SQL analysis queries
and export results for further analysis.

Usage:
    python sql/run_sql_analysis.py
"""

import pandas as pd
import psycopg2
from sqlalchemy import create_engine
import os

# Database configuration
DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "database": "telco_db",
    "user": "postgres",
    "password": "83326874"
}

def get_connection():
    """Create database connection"""
    return psycopg2.connect(**DB_CONFIG)

def get_engine():
    """Create SQLAlchemy engine"""
    url = f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
    return create_engine(url)

def run_query(query, description=""):
    """Run a SQL query and return results"""
    print(f"\n{'='*60}")
    print(f"📊 {description}")
    print(f"{'='*60}")
    
    try:
        with get_connection() as conn:
            df = pd.read_sql(query, conn)
            print(df.to_string(index=False))
            return df
    except Exception as e:
        print(f"❌ Error running query: {e}")
        return None

def main():
    """Run key SQL analysis queries"""
    print("🏆 CHURN PREDICTION SYSTEM - SQL ANALYSIS")
    print("=" * 60)
    
    # Create exports directory if it doesn't exist
    os.makedirs("exports", exist_ok=True)
    
    # 1. Basic churn statistics
    query1 = """
    SELECT COUNT(*) as total_customers,
           SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
           ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate_percent
    FROM customers;
    """
    df1 = run_query(query1, "BASIC CHURN STATISTICS")
    if df1 is not None:
        df1.to_csv("exports/basic_churn_stats.csv", index=False)
    
    # 2. Churn by contract type
    query2 = """
    SELECT contract, 
           COUNT(*) AS total_customers,
           SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
           ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS churn_rate_percent,
           AVG(monthlycharges) as avg_monthly_charges
    FROM customers
    GROUP BY contract
    ORDER BY churn_rate_percent DESC;
    """
    df2 = run_query(query2, "CHURN BY CONTRACT TYPE")
    if df2 is not None:
        df2.to_csv("exports/churn_by_contract.csv", index=False)
    
    # 3. Revenue at risk analysis
    query3 = """
    SELECT 
        contract,
        COUNT(*) as total_customers,
        SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
        ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate_percent,
        AVG(CASE WHEN churn = 'Yes' THEN monthlycharges END) as avg_revenue_per_churned_customer,
        SUM(CASE WHEN churn = 'Yes' THEN monthlycharges ELSE 0 END) as total_revenue_at_risk_monthly,
        SUM(CASE WHEN churn = 'Yes' THEN monthlycharges ELSE 0 END) * 12 as total_revenue_at_risk_annual
    FROM customers
    GROUP BY contract
    ORDER BY total_revenue_at_risk_annual DESC;
    """
    df3 = run_query(query3, "REVENUE AT RISK ANALYSIS")
    if df3 is not None:
        df3.to_csv("exports/revenue_at_risk.csv", index=False)
    
    # 4. Tenure analysis
    query4 = """
    WITH tenure_groups AS (
        SELECT 
            CASE 
                WHEN tenure <= 12 THEN '0-12 months'
                WHEN tenure <= 24 THEN '13-24 months'
                WHEN tenure <= 36 THEN '25-36 months'
                WHEN tenure <= 48 THEN '37-48 months'
                WHEN tenure <= 60 THEN '49-60 months'
                ELSE '60+ months'
            END as tenure_group,
            CASE 
                WHEN tenure <= 12 THEN 1
                WHEN tenure <= 24 THEN 2
                WHEN tenure <= 36 THEN 3
                WHEN tenure <= 48 THEN 4
                WHEN tenure <= 60 THEN 5
                ELSE 6
            END as sort_order,
            churn,
            monthlycharges
        FROM customers
    )
    SELECT 
        tenure_group,
        COUNT(*) as total_customers,
        SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
        ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate_percent,
        AVG(monthlycharges) as avg_monthly_charges
    FROM tenure_groups
    GROUP BY tenure_group, sort_order
    ORDER BY sort_order;
    """
    df4 = run_query(query4, "CHURN BY TENURE GROUPS")
    if df4 is not None:
        df4.to_csv("exports/churn_by_tenure.csv", index=False)
    
    # 5. Executive summary
    query5 = """
    WITH summary_stats AS (
        SELECT 
            COUNT(*) as total_customers,
            SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
            ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate,
            SUM(CASE WHEN churn = 'Yes' THEN monthlycharges ELSE 0 END) as monthly_revenue_at_risk
        FROM customers
    )
    SELECT 
        'Total Customers' as metric,
        total_customers::text as value
    FROM summary_stats
    UNION ALL
    SELECT 
        'Churned Customers' as metric,
        churned_customers::text as value
    FROM summary_stats
    UNION ALL
    SELECT 
        'Overall Churn Rate' as metric,
        churn_rate::text || '%' as value
    FROM summary_stats
    UNION ALL
    SELECT 
        'Monthly Revenue at Risk' as metric,
        '$' || monthly_revenue_at_risk::text as value
    FROM summary_stats
    UNION ALL
    SELECT 
        'Annual Revenue at Risk' as metric,
        '$' || (monthly_revenue_at_risk * 12)::text as value
    FROM summary_stats;
    """
    df5 = run_query(query5, "EXECUTIVE SUMMARY")
    if df5 is not None:
        df5.to_csv("exports/executive_summary.csv", index=False)
    
    print(f"\n{'='*60}")
    print("✅ SQL ANALYSIS COMPLETE!")
    print("📁 Results exported to 'exports/' directory:")
    print("   - basic_churn_stats.csv")
    print("   - churn_by_contract.csv") 
    print("   - revenue_at_risk.csv")
    print("   - churn_by_tenure.csv")
    print("   - executive_summary.csv")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
