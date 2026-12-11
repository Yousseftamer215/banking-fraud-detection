import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

TARGET = "is_fraud"
DROP = ["transaction_id", TARGET]

def load_and_prepare(path="data/bank_transactions.csv", test_size=.2, random_state=42):
    df = pd.read_csv(path)
    df = df.drop_duplicates(subset=["transaction_id"]).copy()
    df["transaction_amount"] = pd.to_numeric(df["transaction_amount"], errors="coerce")
    df["amount_to_customer_avg"] = (
        df["transaction_amount"] / df["avg_customer_amount"].replace(0, 1)
    )
    df["is_night"] = df["hour"].between(0, 5).astype(int)
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    y = df[TARGET].astype(int)
    X = df.drop(columns=DROP)
    categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    prep = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical)
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return df, X_train, X_test, y_train, y_test, prep
