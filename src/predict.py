import joblib
import pandas as pd


# ============================================================
# 1. Load trained model
# ============================================================

MODEL_PATH = "models/churn_model.joblib"

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")


# ============================================================
# 2. Create a new customer
# ============================================================

customer = pd.DataFrame([
    {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.70,
        "TotalCharges": 151.15
    }
])


# ============================================================
# 3. Make prediction
# ============================================================

prediction = model.predict(customer)[0]

probability = model.predict_proba(customer)[0][1]


# ============================================================
# 4. Display result
# ============================================================

print("\n===== CUSTOMER CHURN PREDICTION =====")

if prediction == 1:
    print("Prediction: Customer is likely to CHURN")
else:
    print("Prediction: Customer is likely to STAY")

print(f"Churn probability: {probability:.2%}")