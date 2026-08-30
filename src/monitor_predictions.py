from pathlib import Path
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
LOG_FILE = BASE_DIR / "logs" / "predictions.csv"


def load_predictions():
    """Load prediction logs from CSV."""

    if not LOG_FILE.exists():
        raise FileNotFoundError("Prediction log not found.")

    return pd.read_csv(LOG_FILE)


def calculate_metrics(df):
    """Calculate monitoring metrics from prediction logs."""

    total_predictions = len(df)

    if total_predictions == 0:
        return {
            "total_predictions": 0,
            "churn_predictions": 0,
            "stay_predictions": 0,
            "churn_rate": 0.0,
            "average_probability": 0.0,
        }

    churn_predictions = (df["prediction"] == 1).sum()
    stay_predictions = (df["prediction"] == 0).sum()

    churn_rate = churn_predictions / total_predictions

    average_probability = df["churn_probability"].mean()

    return {
        "total_predictions": total_predictions,
        "churn_predictions": churn_predictions,
        "stay_predictions": stay_predictions,
        "churn_rate": churn_rate,
        "average_probability": average_probability,
    }


def display_metrics(metrics):
    """Display monitoring metrics."""

    print("=" * 50)
    print("CUSTOMER CHURN MODEL MONITORING")
    print("=" * 50)

    print(f"Total predictions        : {metrics['total_predictions']}")
    print(f"Predicted churn          : {metrics['churn_predictions']}")
    print(f"Predicted stay           : {metrics['stay_predictions']}")
    print(f"Churn prediction rate    : {metrics['churn_rate']:.2%}")
    print(
        f"Average churn probability: "
        f"{metrics['average_probability']:.2%}"
    )

    print("=" * 50)


if __name__ == "__main__":
    predictions = load_predictions()
    metrics = calculate_metrics(predictions)
    display_metrics(metrics)