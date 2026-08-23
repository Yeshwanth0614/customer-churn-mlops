import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ============================================================
# 1. Load data
# ============================================================

DATA_PATH = "data/raw/churn.csv"

df = pd.read_csv(DATA_PATH)


# ============================================================
# 2. Clean TotalCharges
# ============================================================

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)


# ============================================================
# 3. Remove customer ID
# ============================================================

df = df.drop(columns=["customerID"])


# ============================================================
# 4. Separate features and target
# ============================================================

X = df.drop(columns=["Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})


# ============================================================
# 5. Define feature types
# ============================================================

numerical_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = [
    column for column in X.columns
    if column not in numerical_features
]


# ============================================================
# 6. Numerical preprocessing
# ============================================================

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)


# ============================================================
# 7. Categorical preprocessing
# ============================================================

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)


# ============================================================
# 8. Combine preprocessing
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            numerical_pipeline,
            numerical_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# ============================================================
# 9. Train/Test split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ============================================================
# 10. Create complete ML pipeline
# ============================================================

model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ]
)


# ============================================================
# 11. Train model
# ============================================================

print("\n===== TRAINING MODEL =====")

model_pipeline.fit(X_train, y_train)

print("Training completed successfully!")


# ============================================================
# 12. Make predictions
# ============================================================

y_pred = model_pipeline.predict(X_test)


# ============================================================
# 13. Evaluate model
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL RESULTS =====")
print(f"Accuracy: {accuracy:.4f}")

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, y_pred))
# ============================================================
# 14. Save trained model
# ============================================================

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "churn_model.joblib")

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(model_pipeline, MODEL_PATH)

print("\n===== MODEL SAVED =====")
print(f"Model saved to: {MODEL_PATH}")