import pandas as pd
import shap
import joblib
from sqlalchemy import create_engine
import os
import matplotlib.pyplot as plt

# ------------------------
# Config
# ------------------------
DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "database": "telco_db",
    "user": "postgres",
    "password": "83326874"
}

MODEL_PATH = "models/xgboost_model.pkl"
PLOT_DIR = "data/results/shap"
os.makedirs(PLOT_DIR, exist_ok=True)

# ------------------------
# Load cleaned data
# ------------------------
print("Loading cleaned data from PostgreSQL...")
engine = create_engine(
    f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
)
df = pd.read_sql("SELECT * FROM cleaned_customers", engine)
X = df.drop(columns=["churn"])

# ------------------------
# Load trained model
# ------------------------
print("Loading trained XGBoost model...")
model = joblib.load(MODEL_PATH)

# ------------------------
# SHAP analysis
# ------------------------
print("Generating SHAP values...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# ------------------------
# Save SHAP plots
# ------------------------
print("Saving SHAP plots...")

# Summary plot (bar)
plt.figure()
shap.summary_plot(shap_values, X, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "shap_summary_bar.png"))
plt.close()

# Summary plot (dot)
plt.figure()
shap.summary_plot(shap_values, X, show=False)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "shap_summary_dot.png"))
plt.close()

print("SHAP plots saved in:", PLOT_DIR)
