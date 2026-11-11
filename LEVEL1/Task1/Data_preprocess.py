"""Codveda ML Internship — Level 1, Task 1: Data Preprocessing."""

from pathlib import Path

import pandas as pd
from scipy.sparse import csr_matrix, save_npz
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "2) Stock Prices Data Set.csv"
OUTPUT_DIR = BASE_DIR / "processed"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load and clean the data.
df = pd.read_csv(DATA_PATH, low_memory=False)
print("Original dataset:", df.shape)

df["date"] = pd.to_datetime(df["date"], errors="coerce")
rows_before = len(df)
df = df.dropna(subset=["date", "symbol", "open", "high", "low", "close", "volume"])
print("Rows removed:", rows_before - len(df))

# Create date-based features and order observations chronologically.
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day_of_week"] = df["date"].dt.dayofweek
df = df.sort_values(["date", "symbol"]).reset_index(drop=True)

numeric_features = [
    "open", "high", "low", "volume",
    "year", "month", "day_of_week",
]
categorical_features = ["symbol"]

X = df[numeric_features + categorical_features]
y = df["close"]

# Split by unique dates so a single date cannot appear in both sets.
unique_dates = df["date"].drop_duplicates().sort_values().to_numpy()
split_index = int(len(unique_dates) * 0.8)
split_date = unique_dates[split_index]

train_mask = df["date"] < split_date
X_train, X_test = X.loc[train_mask], X.loc[~train_mask]
y_train, y_test = y.loc[train_mask], y.loc[~train_mask]

# Fit transformations on training data only to prevent data leakage.
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Store feature matrices efficiently as compressed sparse files.
save_npz(OUTPUT_DIR / "X_train.npz", csr_matrix(X_train_processed))
save_npz(OUTPUT_DIR / "X_test.npz", csr_matrix(X_test_processed))
y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)
pd.Series(preprocessor.get_feature_names_out()).to_csv(
    OUTPUT_DIR / "feature_names.csv", index=False
)

print("\nPreprocessing completed.")
print("Training samples:", X_train_processed.shape[0])
print("Testing samples:", X_test_processed.shape[0])
print("Processed features:", X_train_processed.shape[1])
print("Last training date:", df.loc[train_mask, "date"].max().date())
print("Test starts on:", pd.Timestamp(split_date).date())
print("Remaining missing values:", df.isna().sum().sum())
print("Output directory:", OUTPUT_DIR)
