import os
import subprocess

def run_script(script_path):
    print(f"\nRunning: {script_path}")
    exit_code = os.system(f"python {script_path}")
    if exit_code != 0:
        raise RuntimeError(f"Failed: {script_path}")
    print(f"Fnished: {script_path}")

if __name__ == "__main__":
    print("STEP 1: Clean and prepare data")
    run_script("scripts/load_and_prepare.py")

    print(" STEP 2: Train model(s)")
    run_script("scripts/train_model.py")

    print("STEP 3: Generate SHAP explainer")
    # Write temporary script for SHAP if not already available
    shap_script = "scripts/generate_shap_explainer.py"
    if not os.path.exists(shap_script):
        with open(shap_script, "w") as f:
            f.write('''import pandas as pd
import joblib
import shap
from sqlalchemy import create_engine

DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "database": "telco_db",
    "user": "postgres",
    "password": "83326874"
}

MODEL_PATH = "models/xgboost_model.pkl"
EXPLAINER_PATH = "models/shap_explainer.pkl"

model = joblib.load(MODEL_PATH)
engine = create_engine(
    f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
)
df = pd.read_sql("SELECT * FROM cleaned_customers", engine)
X = df.drop(columns=["churn", "customerid"], errors="ignore")

explainer = shap.Explainer(model, X)
joblib.dump(explainer, EXPLAINER_PATH)
print("SHAP explainer saved to:", EXPLAINER_PATH)''')

    run_script(shap_script)

    print(" STEP 4: Launch Streamlit App")
    subprocess.run(["streamlit", "run", "app/streamlit_app.py"], check=True)
