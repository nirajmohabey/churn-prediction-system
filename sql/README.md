# 📊 SQL Analysis for Churn Prediction System

This directory contains comprehensive SQL analysis queries for the customer churn prediction system.

## 📁 Files

- **`churn_sql_analysis.sql`** - Complete SQL analysis with 16+ queries covering all aspects of churn analysis
- **`run_sql_analysis.py`** - Python script to execute key SQL queries and export results
- **`README.md`** - This documentation file

## 🚀 Quick Start

### Option 1: Run Python Script (Recommended)
```bash
python sql/run_sql_analysis.py
```

### Option 2: Run Individual SQL Queries
Connect to your PostgreSQL database and run queries from `churn_sql_analysis.sql`

## 📊 Analysis Categories

### 1. **Basic Churn Statistics**
- Total customers and churn count
- Overall churn rate (26.54%)
- Churn by gender

### 2. **Contract Type Analysis**
- Month-to-month: 42.71% churn rate
- One year: 11.27% churn rate  
- Two year: 2.83% churn rate

### 3. **Revenue Impact Analysis**
- Monthly revenue at risk: $139,131
- Annual revenue at risk: $1,669,570
- Revenue impact by contract type

### 4. **Tenure Analysis**
- New customers (0-12 months): 47.44% churn rate
- Established customers (13-36 months): 21.63% churn rate
- Loyal customers (37+ months): 6.61% churn rate

### 5. **Demographic Analysis**
- Senior citizen churn patterns
- Partner/dependents impact
- Payment method analysis

### 6. **Advanced Business Insights**
- High-value customer analysis
- Contract + tenure combinations
- ROI calculation scenarios

## 📈 Key Business Insights

### 🎯 **Critical Findings**
1. **Month-to-month contracts** are the highest risk (42.71% churn)
2. **New customers** (0-12 months) have 47.44% churn rate
3. **Annual revenue at risk**: $1.67M from churned customers
4. **Two-year contracts** are most stable (2.83% churn)

### 💰 **Revenue Impact**
- **Monthly Revenue at Risk**: $139,131
- **Annual Revenue at Risk**: $1,669,570
- **Average Revenue per Churned Customer**: $73-87 depending on contract type

### 🎯 **Target Segments for Intervention**
1. **Month-to-month customers** (0-12 months tenure)
2. **High-value customers** (>$80/month)
3. **Electronic check payment** customers

## 📁 Output Files

The analysis generates CSV files in the `exports/` directory:

- `basic_churn_stats.csv` - Overall churn statistics
- `churn_by_contract.csv` - Contract type analysis
- `revenue_at_risk.csv` - Revenue impact by segment
- `churn_by_tenure.csv` - Tenure group analysis
- `executive_summary.csv` - Key metrics for executives

## 🔧 Database Requirements

- **Database**: PostgreSQL
- **Table**: `customers` (Telco churn dataset)
- **Required Columns**: customerid, gender, tenure, monthlycharges, contract, churn, etc.

## 📊 Sample Queries

### Basic Churn Count
```sql
SELECT COUNT(*) as total_customers,
       SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
       ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate_percent
FROM customers;
```

### Churn by Contract Type
```sql
SELECT contract, 
       COUNT(*) AS total_customers,
       SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
       ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS churn_rate_percent
FROM customers
GROUP BY contract
ORDER BY churn_rate_percent DESC;
```

## 🎯 Business Applications

### 1. **Campaign Targeting**
- Focus on month-to-month customers
- Prioritize new customers (0-12 months)
- Target high-value customers

### 2. **ROI Calculations**
- Use revenue at risk data for campaign ROI
- Calculate potential savings from churn reduction
- Segment-based intervention strategies

### 3. **Product Strategy**
- Encourage longer contract terms
- Focus on customer retention in first year
- Develop loyalty programs for established customers

## 🔍 Data Quality Notes

- All queries include data quality checks
- Missing value analysis included
- Range validation for key metrics
- Consistent formatting across all outputs

## 📞 Support

For questions about the SQL analysis or to request additional queries, please refer to the main project documentation or contact the development team.
