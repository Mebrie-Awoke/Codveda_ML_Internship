"""Level 2, Task 1: Logistic Regression for customer churn classification.

Place the supplied churn CSV in this script's Data/ directory. The script
selects the largest CSV in that directory, detects a common churn target
column, preprocesses numeric/categorical features without data leakage,
and reports classification and ROC metrics.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, RocCurveDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder

DATA_DIR = Path(__file__).resolve().parent / "Data"
TARGET_CANDIDATES = (
    "churn", "exited", "attrition", "customer_churn",
    "churned", "churn_value", "is_churn"
)


def load_dataset():
    files = list(DATA_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV found in {DATA_DIR}. Copy the supplied churn CSV into this folder."
        )
    # If both the 20% and 80% churn files are present, use the larger one.
    csv_path = max(files, key=lambda path: path.stat().st_size)
    data = pd.read_csv(csv_path)
    data.columns = [str(column).strip() for column in data.columns]
    target_lookup = {column.lower().replace(" ", "_"): column for column in data.columns}
    target = next(
        (target_lookup[name] for name in TARGET_CANDIDATES if name in target_lookup),
        None
    )
    if target is None:
        raise ValueError(
            "Could not identify the churn target column. Rename it to 'Churn' "
            f"or update TARGET_CANDIDATES. Available columns: {list(data.columns)}"
        )
    return data, target, csv_path


def main():
    data, target, csv_path = load_dataset()
    data = data.drop_duplicates().dropna(subset=[target]).copy()

    y_raw = data.pop(target)
    # Remove identifier-like columns that do not represent useful predictors.
    id_columns = [
        column for column in data.columns
        if column.lower().replace(" ", "_") in {
            "customerid", "customer_id", "row_number", "surname", "id"
        }
    ]
    data = data.drop(columns=id_columns, errors="ignore")

    if y_raw.nunique() != 2:
        raise ValueError(
            f"Logistic Regression here expects a binary target; "
            f"'{target}' has {y_raw.nunique()} distinct values."
        )

    y = LabelEncoder().fit_transform(y_raw.astype(str).str.strip())
    X = data.replace(r"^\\s*$", np.nan, regex=True)
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    print(f"Dataset: {csv_path.name}")
    print(f"Rows used: {len(data)} | Features: {X.shape[1]} | Target: {target}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"ROC-AUC:  {roc_auc_score(y_test, probabilities):.4f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    feature_names = model.named_steps["preprocess"].get_feature_names_out()
    coefficients = model.named_steps["classifier"].coef_[0]
    coef_table = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
        "odds_ratio": np.exp(np.clip(coefficients, -50, 50)),
    })
    print("\nLargest coefficient effects (odds ratios):")
    print(coef_table.reindex(
        coef_table["coefficient"].abs().sort_values(ascending=False).index
    ).head(15).to_string(index=False))

    RocCurveDisplay.from_predictions(y_test, probabilities)
    plt.title("Logistic Regression – ROC Curve")
    plt.tight_layout()
    output = Path(__file__).resolve().parent / "roc_curve.png"
    plt.savefig(output, dpi=150)
    print(f"\nROC curve saved to: {output}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
