import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import psycopg2
from sqlalchemy import create_engine
import os

# ------------------------
# Configuration
# ------------------------
DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "database": "telco_db",
    "user": "postgres",
    "password": "83326874"
}

TABLE_NAME = "customers"
CLEANED_DATA_PATH = os.path.join("data", "cleaned_telco.csv")
PLOT_DIR = os.path.join("data", "results", "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# ------------------------
# Load data from PostgreSQL
# ------------------------
print("Connecting to PostgreSQL...")
conn = psycopg2.connect(**DB_CONFIG)

query = f"SELECT * FROM {TABLE_NAME};"
df = pd.read_sql(query, conn)
conn.close()

# Convert all column names to lowercase for consistency
df.columns = df.columns.str.lower()

print("Data loaded from PostgreSQL.")
print("Initial shape:", df.shape)
print("Columns:", df.columns.tolist())

# ------------------------
# Data Cleaning
# ------------------------
df['totalcharges'] = pd.to_numeric(df['totalcharges'], errors='coerce')
df['totalcharges'].fillna(df['totalcharges'].median(), inplace=True)

df.drop(columns=['customerid'], inplace=True)

# Binary encoding for yes/no columns
binary_cols = ['partner', 'dependents', 'phoneservice', 'paperlessbilling', 'churn']
for col in binary_cols:
    df[col] = df[col].map({'Yes': 1, 'No': 0})

# Encode gender
df['gender'] = df['gender'].map({'Female': 0, 'Male': 1})
df.rename(columns={'gender': 'gender_male'}, inplace=True)

# ------------------------
# Feature Engineering
# ------------------------
df['tenuregroup'] = pd.cut(
    df['tenure'],
    bins=[0, 12, 24, 48, 72],
    labels=['0-1yr', '1-2yr', '2-4yr', '4-6yr']
)

categorical_cols = [
    'multiplelines', 'internetservice', 'onlinesecurity', 'onlinebackup',
    'deviceprotection', 'techsupport', 'streamingtv', 'streamingmovies',
    'contract', 'paymentmethod', 'tenuregroup'
]

df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# ------------------------
# EDA Plots
# ------------------------
print("Generating EDA plots...")

# Churn count
plt.figure(figsize=(5, 4))
sns.countplot(x='churn', data=df)
plt.title("Churn Distribution")
plt.savefig(os.path.join(PLOT_DIR, "churn_distribution.png"))
plt.close()

# MonthlyCharges vs Churn
plt.figure(figsize=(6, 4))
sns.boxplot(x='churn', y='monthlycharges', data=df)
plt.title("Monthly Charges vs Churn")
plt.savefig(os.path.join(PLOT_DIR, "monthlycharges_vs_churn.png"))
plt.close()

# Tenure vs Churn
plt.figure(figsize=(6, 4))
sns.boxplot(x='churn', y='tenure', data=df)
plt.title("Tenure vs Churn")
plt.savefig(os.path.join(PLOT_DIR, "tenure_vs_churn.png"))
plt.close()

# Churn by Contract Type (Month-to-month)
contract_col = 'contract_month-to-month'
if contract_col in df.columns:
    plt.figure(figsize=(6, 4))
    sns.countplot(x=df[contract_col], hue=df['churn'])
    plt.title("Churn by Contract Type (Month-to-month)")
    plt.savefig(os.path.join(PLOT_DIR, "churn_by_contract_type.png"))
    plt.close()

# Churn by Payment Method (Electronic check)
payment_col = 'paymentmethod_electronic check'
if payment_col in df.columns:
    plt.figure(figsize=(6, 4))
    sns.countplot(x=df[payment_col], hue=df['churn'])
    plt.title("Churn by Electronic Payment Method")
    plt.savefig(os.path.join(PLOT_DIR, "churn_by_payment_method.png"))
    plt.close()

# ------------------------
# Save cleaned data
# ------------------------
print("Final shape after processing:", df.shape)
df.to_csv(CLEANED_DATA_PATH, index=False)
print(f"Cleaned data saved to: {CLEANED_DATA_PATH}")
print(f"EDA plots saved to: {PLOT_DIR}")


# Save cleaned dataframe to PostgreSQL
print("Saving cleaned data to PostgreSQL table 'cleaned_customers'...")

engine = create_engine(
    f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
)

df.to_sql("cleaned_customers", engine, if_exists="replace", index=False)

print("Cleaned data saved to database table: cleaned_customers")
