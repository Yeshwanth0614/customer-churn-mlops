import pandas as pd

from src.monitor_predictions import calculate_metrics


def test_calculate_metrics():

    df = pd.DataFrame({
        "prediction": [1, 0, 1, 1],
        "churn_probability": [0.80, 0.20, 0.90, 0.70]
    })

    metrics = calculate_metrics(df)

    assert metrics["total_predictions"] == 4
    assert metrics["churn_predictions"] == 3
    assert metrics["stay_predictions"] == 1
    assert metrics["churn_rate"] == 0.75
    assert abs(metrics["average_probability"] - 0.65) < 1e-9


def test_empty_predictions():

    df = pd.DataFrame({
        "prediction": [],
        "churn_probability": []
    })

    metrics = calculate_metrics(df)

    assert metrics["total_predictions"] == 0
    assert metrics["churn_predictions"] == 0
    assert metrics["stay_predictions"] == 0
    assert metrics["churn_rate"] == 0.0
    assert metrics["average_probability"] == 0.0