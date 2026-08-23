from pathlib import Path
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
LOG_FILE = BASE_DIR / "logs" / "predictions.csv"


# Check whether log exists
if not LOG_FILE.exists():
    print("Prediction log not found.")
    exit()


# Load predictions
df = pd.read_csv(LOG_FILE)


# Monitoring metrics
total_predictions = len(df)

churn_predictions = (df["prediction"] == 1).sum()

stay_predictions = (df["prediction"] == 0).sum()

churn_rate = churn_predictions / total_predictions

average_probability = df["churn_probability"].mean()


# Display results
print("=" * 50)
print("CUSTOMER CHURN MODEL MONITORING")
print("=" * 50)

print(f"Total predictions       : {total_predictions}")
print(f"Predicted churn         : {churn_predictions}")
print(f"Predicted stay          : {stay_predictions}")
print(f"Churn prediction rate   : {churn_rate:.2%}")
print(f"Average churn probability: {average_probability:.2%}")

print("=" * 50)