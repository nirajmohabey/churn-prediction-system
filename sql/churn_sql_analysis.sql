-- =====================================================
-- 🏆 CHURN PREDICTION SYSTEM - SQL ANALYSIS
-- =====================================================
-- This file contains comprehensive SQL queries for analyzing
-- customer churn patterns in the Telco dataset.
-- 
-- Database: telco_db
-- Tables: customers, cleaned_customers
-- =====================================================

-- =====================================================
-- 📊 BASIC CHURN STATISTICS
-- =====================================================

-- 1. Total churn count
SELECT COUNT(*) as total_customers,
       SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
       ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate_percent
FROM customers;

-- 2. Churn count by gender
SELECT gender, 
       COUNT(*) as total_customers,
       SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
       ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate_percent
FROM customers
GROUP BY gender
ORDER BY churn_rate_percent DESC;

-- 3. Average revenue loss from churned customers
SELECT 
    AVG(monthlycharges) as avg_monthly_revenue_lost,
    SUM(monthlycharges) as total_monthly_revenue_lost,
    COUNT(*) as churned_customers
FROM customers
WHERE churn = 'Yes';

-- =====================================================
-- 📈 CHURN BY CONTRACT TYPE
-- =====================================================

-- 4. Churn rates by contract type (Key Business Insight)
SELECT contract, 
       COUNT(*) AS total_customers,
       SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
       ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS churn_rate_percent,
       AVG(monthlycharges) as avg_monthly_charges
FROM customers
GROUP BY contract
ORDER BY churn_rate_percent DESC;

-- 5. Revenue impact by contract type
SELECT contract,
       SUM(CASE WHEN churn = 'Yes' THEN monthlycharges ELSE 0 END) as revenue_lost_monthly,
       COUNT(CASE WHEN churn = 'Yes' THEN 1 END) as churned_customers,
       AVG(CASE WHEN churn = 'Yes' THEN monthlycharges END) as avg_revenue_per_churned_customer
FROM customers
GROUP BY contract
ORDER BY revenue_lost_monthly DESC;

-- =====================================================
-- 💰 TENURE ANALYSIS
-- =====================================================

-- 6. Churn by tenure groups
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

-- =====================================================
-- 💳 PAYMENT METHOD ANALYSIS
-- =====================================================

-- 7. Churn by payment method
SELECT paymentmethod,
       COUNT(*) as total_customers,
       SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
       ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate_percent,
       AVG(monthlycharges) as avg_monthly_charges
FROM customers
GROUP BY paymentmethod
ORDER BY churn_rate_percent DESC;

-- =====================================================
-- 🌐 INTERNET SERVICE ANALYSIS
-- =====================================================

-- 8. Churn by internet service type
SELECT internetservice,
       COUNT(*) as total_customers,
       SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
       ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate_percent,
       AVG(monthlycharges) as avg_monthly_charges
FROM customers
GROUP BY internetservice
ORDER BY churn_rate_percent DESC;

-- =====================================================
-- 👥 DEMOGRAPHIC ANALYSIS
-- =====================================================

-- 9. Churn by senior citizen status
SELECT 
    CASE WHEN seniorcitizen = 1 THEN 'Senior Citizen' ELSE 'Non-Senior' END as customer_type,
    COUNT(*) as total_customers,
    SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
    ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate_percent,
    AVG(monthlycharges) as avg_monthly_charges
FROM customers
GROUP BY seniorcitizen
ORDER BY churn_rate_percent DESC;

-- 10. Churn by partner and dependents status
SELECT 
    CASE WHEN partner = 'Yes' THEN 'Has Partner' ELSE 'No Partner' END as partner_status,
    CASE WHEN dependents = 'Yes' THEN 'Has Dependents' ELSE 'No Dependents' END as dependents_status,
    COUNT(*) as total_customers,
    SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
    ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate_percent
FROM customers
GROUP BY partner, dependents
ORDER BY churn_rate_percent DESC;

-- =====================================================
-- 💡 ADVANCED BUSINESS INSIGHTS
-- =====================================================

-- 11. High-value customer churn analysis
SELECT 
    CASE 
        WHEN monthlycharges >= 80 THEN 'High Value (≥$80)'
        WHEN monthlycharges >= 60 THEN 'Medium Value ($60-79)'
        ELSE 'Low Value (<$60)'
    END as customer_value_tier,
    COUNT(*) as total_customers,
    SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
    ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate_percent,
    AVG(monthlycharges) as avg_monthly_charges,
    SUM(CASE WHEN churn = 'Yes' THEN monthlycharges ELSE 0 END) as revenue_at_risk_monthly
FROM customers
GROUP BY 
    CASE 
        WHEN monthlycharges >= 80 THEN 'High Value (≥$80)'
        WHEN monthlycharges >= 60 THEN 'Medium Value ($60-79)'
        ELSE 'Low Value (<$60)'
    END
ORDER BY avg_monthly_charges DESC;

-- 12. Contract + Tenure combination analysis
SELECT 
    contract,
    CASE 
        WHEN tenure <= 12 THEN 'New (≤12 months)'
        WHEN tenure <= 36 THEN 'Established (13-36 months)'
        ELSE 'Loyal (37+ months)'
    END as customer_lifecycle,
    COUNT(*) as total_customers,
    SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
    ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate_percent,
    AVG(monthlycharges) as avg_monthly_charges
FROM customers
GROUP BY contract, 
    CASE 
        WHEN tenure <= 12 THEN 'New (≤12 months)'
        WHEN tenure <= 36 THEN 'Established (13-36 months)'
        ELSE 'Loyal (37+ months)'
    END
ORDER BY contract, customer_lifecycle;

-- =====================================================
-- 🎯 ROI CALCULATION QUERIES
-- =====================================================

-- 13. Revenue at risk by segment (for ROI calculations)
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

-- 14. Potential savings from churn reduction (5%, 10%, 15% scenarios)
SELECT 
    contract,
    COUNT(CASE WHEN churn = 'Yes' THEN 1 END) as current_churned_customers,
    AVG(CASE WHEN churn = 'Yes' THEN monthlycharges END) as avg_monthly_revenue_per_customer,
    -- 5% reduction scenario
    ROUND(COUNT(CASE WHEN churn = 'Yes' THEN 1 END) * 0.05) as customers_saved_5pct,
    ROUND(COUNT(CASE WHEN churn = 'Yes' THEN 1 END) * 0.05 * AVG(CASE WHEN churn = 'Yes' THEN monthlycharges END)) as monthly_savings_5pct,
    -- 10% reduction scenario
    ROUND(COUNT(CASE WHEN churn = 'Yes' THEN 1 END) * 0.10) as customers_saved_10pct,
    ROUND(COUNT(CASE WHEN churn = 'Yes' THEN 1 END) * 0.10 * AVG(CASE WHEN churn = 'Yes' THEN monthlycharges END)) as monthly_savings_10pct,
    -- 15% reduction scenario
    ROUND(COUNT(CASE WHEN churn = 'Yes' THEN 1 END) * 0.15) as customers_saved_15pct,
    ROUND(COUNT(CASE WHEN churn = 'Yes' THEN 1 END) * 0.15 * AVG(CASE WHEN churn = 'Yes' THEN monthlycharges END)) as monthly_savings_15pct
FROM customers
GROUP BY contract
ORDER BY monthly_savings_15pct DESC;

-- =====================================================
-- 📊 SUMMARY DASHBOARD QUERIES
-- =====================================================

-- 15. Executive summary for dashboard
SELECT 
    'Total Customers' as metric,
    COUNT(*)::text as value
FROM customers
UNION ALL
SELECT 
    'Churned Customers' as metric,
    SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END)::text as value
FROM customers
UNION ALL
SELECT 
    'Overall Churn Rate' as metric,
    ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2)::text || '%' as value
FROM customers
UNION ALL
SELECT 
    'Monthly Revenue at Risk' as metric,
    '$' || ROUND(SUM(CASE WHEN churn = 'Yes' THEN monthlycharges ELSE 0 END)::numeric, 2)::text as value
FROM customers
UNION ALL
SELECT 
    'Annual Revenue at Risk' as metric,
    '$' || ROUND((SUM(CASE WHEN churn = 'Yes' THEN monthlycharges ELSE 0 END) * 12)::numeric, 2)::text as value
FROM customers;

-- =====================================================
-- 🔍 DATA QUALITY CHECKS
-- =====================================================

-- 16. Data quality assessment
SELECT 
    'Missing Values Check' as check_type,
    COUNT(*) - COUNT(customerid) as customerid_missing,
    COUNT(*) - COUNT(gender) as gender_missing,
    COUNT(*) - COUNT(tenure) as tenure_missing,
    COUNT(*) - COUNT(monthlycharges) as monthlycharges_missing,
    COUNT(*) - COUNT(churn) as churn_missing
FROM customers
UNION ALL
SELECT 
    'Data Range Check' as check_type,
    MIN(tenure) as min_tenure,
    MAX(tenure) as max_tenure,
    MIN(monthlycharges) as min_monthly_charges,
    MAX(monthlycharges) as max_monthly_charges,
    NULL as placeholder
FROM customers;

-- =====================================================
-- 📝 QUERY EXECUTION NOTES
-- =====================================================
/*
EXECUTION INSTRUCTIONS:
1. Connect to PostgreSQL database 'telco_db'
2. Ensure 'customers' table exists with Telco churn data
3. Run queries individually or as a batch
4. Results can be exported to CSV for further analysis
5. Use these insights for ML model feature engineering

BUSINESS INSIGHTS TO LOOK FOR:
- Month-to-month contracts have highest churn rates
- New customers (0-12 months) are most at risk
- High-value customers (>$80/month) represent significant revenue at risk
- Electronic check payment method correlates with higher churn
- Fiber optic internet customers have higher churn rates

ROI CALCULATION USAGE:
- Use revenue at risk queries to calculate campaign ROI
- Segment analysis helps target high-impact customer groups
- Tenure analysis identifies optimal intervention timing
*/
