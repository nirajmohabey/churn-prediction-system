import pandas as pd
import joblib
import os

# ------------------------
# Config
# ------------------------
MODEL_PATH = "models/xgboost_model.pkl"
INPUT_FILE = "data/new_customers.csv"
OUTPUT_FILE = "data/new_customers_predictions.csv"

# ------------------------
# Load Model
# ------------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Trained model not found. Please train it first.")

model = joblib.load(MODEL_PATH)

# ------------------------
# Load New Customer Data
# ------------------------
if not os.path.exists(INPUT_FILE):
    print(f"{INPUT_FILE} not found. Creating sample input...")

    # Placeholder feature vector based on known columns
    sample = pd.DataFrame([{
        'seniorcitizen': 0,
        'tenure': 12,
        'monthlycharges': 70.0,
        'totalcharges': 850.0,
        'partner': 1,
        'dependents': 0,
        'phoneservice': 1,
        'paperlessbilling': 1,
        'gender_male': 1,
        # Add all required one-hot columns with default 0
    }])

    # You must add the same one-hot encoded columns used in training
    print("Please prepare a full-feature CSV using training schema.")
    sample.to_csv("data/example_customer_input.csv", index=False)
    exit()

# Load actual new data
df = pd.read_csv(INPUT_FILE)

# Predict churn probabilities
probs = model.predict_proba(df)[:, 1]
df['churn_probability'] = probs

# Classify as churn if probability > 0.5
df['predicted_churn'] = (df['churn_probability'] > 0.5).astype(int)

# Save output
df.to_csv(OUTPUT_FILE, index=False)
print(f"Predictions saved to {OUTPUT_FILE}")
