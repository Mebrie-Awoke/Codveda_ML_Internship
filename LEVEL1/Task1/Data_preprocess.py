
# ============================================================
# CODVEDA MACHINE LEARNING INTERNSHIP
# LEVEL 1 - TASK 1: DATA PREPROCESSING
# ============================================================

from pathlib import Path

import pandas as pd
from scipy.sparse import csr_matrix, save_npz
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split


# 1. LOAD DATASET
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "2) Stock Prices Data Set.csv"
OUTPUT_DIR = BASE_DIR / "processed"
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH, low_memory=False)

print("Original dataset:", df.shape)


# 2. CLEAN MISSING VALUES
df["date"] = pd.to_datetime(df["date"])

missing_rows = df.isnull().any(axis=1).sum()
df.dropna(subset=["open", "high", "low"], inplace=True)

print("Rows removed:", missing_rows)
print("Dataset after cleaning:", df.shape)


# 3. FEATURE ENGINEERING
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day_of_week"] = df["date"].dt.dayofweek

# Sort chronologically to prevent future data
# from appearing in the training set.
df = df.sort_values(["date", "symbol"]).reset_index(drop=True)


# 4. DEFINE FEATURES AND TARGET
numeric_features = [
    "open", "high", "low", "volume",
    "year", "month", "day_of_week"
]

categorical_features = ["symbol"]

X = df[numeric_features + categorical_features]
y = df["close"]


# 5. SPLIT DATA (80% TRAINING, 20% TESTING)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    shuffle=False
)


# 6. ENCODE AND SCALE FEATURES
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)


# 7. SAVE PROCESSED DATA
save_npz(
    OUTPUT_DIR / "X_train.npz",
    csr_matrix(X_train_processed)
)

save_npz(
    OUTPUT_DIR / "X_test.npz",
    csr_matrix(X_test_processed)
)

y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)

# Save feature names for future reference
pd.Series(preprocessor.get_feature_names_out()).to_csv(
    OUTPUT_DIR / "feature_names.csv",
    index=False
)


# 8. FINAL REPORT
print("\n" + "=" * 50)
print("DATA PREPROCESSING COMPLETED")
print("=" * 50)

print("Training samples:", X_train_processed.shape[0])
print("Testing samples:", X_test_processed.shape[0])
print("Total processed features:", X_train_processed.shape[1])

print("\nRemaining missing values:", df.isnull().sum().sum())

print("\nProcessed files saved in:", OUTPUT_DIR)
