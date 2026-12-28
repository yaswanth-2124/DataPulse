import pandas as pd
from sklearn.ensemble import IsolationForest


def detect_anomalies(df, contamination=0.1):

    result = df.copy()

    numeric_columns = result.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # Ignore ID columns
    numeric_columns = [
        col for col in numeric_columns
        if not col.lower().endswith("_id")
    ]

    result["Anomaly"] = "Normal"
    result["Anomaly_Score"] = 0.0

    if not numeric_columns or len(result) < 10:
        return result

    # Fill missing numerical values
    numeric_data = result[numeric_columns].copy()

    numeric_data = numeric_data.fillna(
        numeric_data.median()
    ).fillna(0)

    # Machine learning anomaly detection
    model = IsolationForest(
        contamination=contamination,
        random_state=42
    )

    predictions = model.fit_predict(numeric_data)

    scores = model.decision_function(numeric_data)

    result["Anomaly"] = [
        "Anomaly" if value == -1 else "Normal"
        for value in predictions
    ]

    result["Anomaly_Score"] = scores

    return result