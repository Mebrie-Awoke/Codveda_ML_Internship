"""Level 3, Task 1: Tuned Random Forest classifier for customer churn."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.feature_selection import VarianceThreshold

DATA_DIR = Path(__file__).resolve().parent / "Data"
TARGET_NAMES = {"churn", "exited", "attrition", "customer_churn", "churned", "churn_value", "is_churn"}


def load_data():
    files = list(DATA_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV found in {DATA_DIR}. Copy the supplied churn-bigml-80.csv into this folder."
        )
    path = max(files, key=lambda p: p.stat().st_size)
    frame = pd.read_csv(path)
    frame.columns = [str(c).strip() for c in frame.columns]
    lookup = {c.lower().replace(" ", "_"): c for c in frame.columns}
    target = next((lookup[n] for n in TARGET_NAMES if n in lookup), None)
    if target is None:
        raise ValueError(f"Could not find a binary churn target. Columns: {list(frame.columns)}")
    return frame, target, path


def main():
    data, target, path = load_data()
    data = data.drop_duplicates().dropna(subset=[target]).copy()
    y_raw = data.pop(target).astype(str).str.strip()
    if y_raw.nunique() != 2:
        raise ValueError(f"Expected a binary target; found {y_raw.nunique()} classes.")
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    id_cols = [c for c in data.columns if c.lower().replace(" ", "_") in
               {"customerid", "customer_id", "row_number", "surname", "id"}]
    X = data.drop(columns=id_cols).replace(r"^\s*$", np.nan, regex=True)
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()

    prep = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    pipeline = Pipeline([
        ("preprocess", prep),
        ("remove_constant", VarianceThreshold()),
        ("classifier", RandomForestClassifier(random_state=42, class_weight="balanced_subsample", n_jobs=-1)),
    ])
    params = {
        "classifier__n_estimators": [200, 300, 500],
        "classifier__max_depth": [None, 10, 20],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__max_features": ["sqrt", "log2"],
    }
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    search = RandomizedSearchCV(
        pipeline, params, n_iter=15, scoring="f1_macro",
        cv=5, random_state=42, n_jobs=-1, verbose=1
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    pred = model.predict(X_test)

    print(f"Dataset: {path.name} | Rows: {len(X)} | Features: {X.shape[1]}")
    print(f"Target: {target} | Classes: {list(encoder.classes_)}")
    print(f"Best parameters: {search.best_params_}")
    print(f"Best 5-fold CV macro-F1: {search.best_score_:.4f}")
    print(f"Test accuracy: {accuracy_score(y_test, pred):.4f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, pred))
    print("\nClassification report:")
    print(classification_report(y_test, pred, target_names=[str(c) for c in encoder.classes_], zero_division=0))

    names = model.named_steps["preprocess"].get_feature_names_out()
    names = model.named_steps["remove_constant"].get_feature_names_out(names)
    importances = model.named_steps["classifier"].feature_importances_
    top = pd.Series(importances, index=names).sort_values(ascending=False).head(15).sort_values()
    plt.figure(figsize=(9, 6))
    top.plot(kind="barh")
    plt.xlabel("Feature importance")
    plt.title("Random Forest – Top 15 Feature Importances")
    plt.tight_layout()
    output = Path(__file__).resolve().parent / "feature_importance.png"
    plt.savefig(output, dpi=160)
    print(f"\nFeature importance chart saved to: {output}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
