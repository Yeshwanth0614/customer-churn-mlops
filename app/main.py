from pathlib import Path
from datetime import datetime
import csv

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


# ============================================================
# 1. Project paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "predictions.csv"

LOG_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. Model loading
# ============================================================

def load_model():
    return joblib.load(MODEL_PATH)
# ============================================================
# 3. Create FastAPI application
# ============================================================

app = FastAPI(
    title="Customer Churn Prediction API",
    description="MLOps API for predicting customer churn",
    version="1.0.0"
)


# ============================================================
# 4. Define input schema
# ============================================================

class Customer(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


# ============================================================
# 5. Prediction logging function
# ============================================================

def log_prediction(prediction, probability):

    file_exists = LOG_FILE.exists()

    with open(LOG_FILE, "a", newline="") as file:

        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "prediction",
                "churn_probability"
            ])

        writer.writerow([
            datetime.now().isoformat(),
            prediction,
            round(probability, 4)
        ])


# ============================================================
# 6. Health check endpoint
# ============================================================

@app.get("/")
def health_check():

    return {
        "status": "healthy",
        "service": "customer-churn-api"
    }


# ============================================================
# 7. Prediction endpoint
# ============================================================

@app.post("/predict")
def predict_churn(customer: Customer):

    customer_data = pd.DataFrame([customer.model_dump()])
    
    model = load_model()

    prediction = int(model.predict(customer_data)[0])

    probability = float(
        model.predict_proba(customer_data)[0][1]
    )

    # Log prediction
    log_prediction(prediction, probability)

    return {
        "prediction": prediction,
        "churn_probability": round(probability, 4),
        "result": (
            "Customer is likely to churn"
            if prediction == 1
            else "Customer is likely to stay"
        )
    }