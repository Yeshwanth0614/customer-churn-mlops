import pandas as pd

DATA_PATH = "data/raw/churn.csv"

df = pd.read_csv(DATA_PATH)

print("\n===== DATASET SHAPE =====")
print(df.shape)

print("\n===== FIRST 5 ROWS =====")
print(df.head())

print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

print("\n===== DATA TYPES =====")
print(df.dtypes)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== TARGET DISTRIBUTION =====")
print(df["Churn"].value_counts())

print("\n===== DATASET INFO =====")
df.info()

print("\n===== TOTAL CHARGES UNIQUE VALUES AROUND BLANKS =====")
print(
    df.loc[
        df["TotalCharges"].astype(str).str.strip() == "",
        ["customerID", "tenure", "TotalCharges", "Churn"]
    ]
)

print("\n===== UNIQUE VALUES IN CATEGORICAL COLUMNS =====")

categorical_columns = df.select_dtypes(include=["str"]).columns

for column in categorical_columns:
    print(f"\n{column}:")
    print(df[column].unique())