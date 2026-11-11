"""Codveda ML Internship — Level 1, Task 2: Simple Linear Regression.

Predicts Boston-area median house values using the supplied housing dataset.
"""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "4) house Prediction Data Set.csv"

# The supplied file has no header row and uses whitespace separators.
COLUMNS = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE",
    "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT", "MEDV",
]
TARGET = "MEDV"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH, sep=r"\s+", header=None, names=COLUMNS)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.drop_duplicates().dropna(subset=[TARGET])

    X = df.drop(columns=TARGET)
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Impute missing feature values using training data only.
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        LinearRegression(),
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    regression = model.named_steps["linearregression"]

    print("Linear Regression — House Price Prediction")
    print("-" * 45)
    print(f"Dataset shape: {df.shape}")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"R-squared: {r2_score(y_test, predictions):.4f}")
    print(f"Mean Squared Error: {mean_squared_error(y_test, predictions):.4f}")

    print("\nIntercept:", round(regression.intercept_, 4))
    print("\nFeature coefficients:")
    coefficients = pd.Series(regression.coef_, index=X.columns)
    for feature, value in coefficients.sort_values(
        key=abs, ascending=False
    ).items():
        direction = "increases" if value > 0 else "decreases"
        print(f"{feature:8s} {value:10.4f}  (one-unit increase {direction} prediction)")

    print("\nNote: MEDV is the median value of owner-occupied homes,")
    print("measured in thousands of US dollars in this historical dataset.")


if __name__ == "__main__":
    main()
