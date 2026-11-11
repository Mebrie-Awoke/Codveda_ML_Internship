"""Codveda ML Internship — Level 1, Task 3: KNN Classification.

Classifies houses into low, medium, and high value groups using the
provided housing dataset. MEDV is converted from a continuous value
into three categories using training-set tertiles.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "4) house Prediction Data Set.csv"

COLUMNS = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE",
    "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT", "MEDV",
]
TARGET = "MEDV"
CLASS_NAMES = ["Low", "Medium", "High"]


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    # Load and clean the whitespace-separated dataset.
    df = pd.read_csv(DATA_PATH, sep=r"\\s+", header=None, names=COLUMNS)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.drop_duplicates().dropna(subset=[TARGET])

    X = df.drop(columns=TARGET)
    y = df[TARGET]

    # Split before creating class boundaries to avoid using test targets
    # when defining the categories.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    lower, upper = np.quantile(y_train, [1 / 3, 2 / 3])
    bins = [-np.inf, lower, upper, np.inf]

    y_train = pd.cut(
        y_train, bins=bins, labels=CLASS_NAMES, include_lowest=True
    )
    y_test = pd.cut(
        y_test, bins=bins, labels=CLASS_NAMES, include_lowest=True
    )

    # Impute, scale, and classify. Scaling is important for distance-based KNN.
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5),
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("KNN Classification — House Value Groups")
    print("-" * 45)
    print(f"Dataset records: {len(df)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Class boundaries (MEDV): {lower:.2f}, {upper:.2f}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")

    print("\\nConfusion Matrix (Low, Medium, High):")
    print(confusion_matrix(y_test, predictions, labels=CLASS_NAMES))

    print("\\nClassification Report:")
    print(
        classification_report(
            y_test, predictions, labels=CLASS_NAMES,
            target_names=CLASS_NAMES, zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
