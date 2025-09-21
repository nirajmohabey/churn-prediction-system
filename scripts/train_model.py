import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import os

# ------------------------
# Database config
# ------------------------
DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "database": "telco_db",
    "user": "postgres",
    "password": "83326874"
}

# ------------------------
# Paths
# ------------------------
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# ------------------------
# Load data from PostgreSQL
# ------------------------
print("Loading cleaned data from PostgreSQL...")

engine = create_engine(
    f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
)

df = pd.read_sql("SELECT * FROM cleaned_customers", engine)
print("Shape of dataset:", df.shape)

# ------------------------
# Feature matrix and target
# ------------------------
X = df.drop(columns=["churn"])
y = df["churn"]

# ------------------------
# Train/test split
# ------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------
# Logistic Regression
# ------------------------
print("Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

print("\nLogistic Regression Performance:")
print(classification_report(y_test, y_pred_lr))
print("ROC AUC:", roc_auc_score(y_test, lr_model.predict_proba(X_test)[:, 1]))

joblib.dump(lr_model, os.path.join(MODEL_DIR, "logistic_regression_model.pkl"))

# ------------------------
# XGBoost Classifier
# ------------------------
print("Training XGBoost Classifier...")
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)

print("\nXGBoost Performance:")
print(classification_report(y_test, y_pred_xgb))
print("ROC AUC:", roc_auc_score(y_test, xgb_model.predict_proba(X_test)[:, 1]))

joblib.dump(xgb_model, os.path.join(MODEL_DIR, "xgboost_model.pkl"))

print("\nModels saved to 'models/' directory.")
