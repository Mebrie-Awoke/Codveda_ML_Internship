"""Level 3, Task 2: Compare linear and RBF SVMs for customer churn."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, roc_auc_score, RocCurveDisplay
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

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


def plot_boundary(X_train, y_train, feature_names, kernel, c_value, gamma):
    # This 2-feature plot is an illustration only; evaluation uses every available feature.
    preferred = ["total day minutes", "customer service calls"]
    by_normalized = {c.lower().strip(): c for c in X_train.columns}
    selected = [by_normalized[n] for n in preferred if n in by_normalized]
    numeric = X_train.select_dtypes(include=["number"]).columns.tolist()
    if len(selected) < 2:
        selected = numeric[:2]
    if len(selected) < 2:
        print("Skipping decision-boundary plot: fewer than two numeric features.")
        return

    x2 = X_train[selected].copy()
    x2 = x2.fillna(x2.median())
    scaler = StandardScaler()
    z = scaler.fit_transform(x2)
    model = SVC(kernel=kernel, C=c_value, gamma=gamma, class_weight="balanced")
    model.fit(z, y_train)

    x_min, x_max = z[:, 0].min() - 1, z[:, 0].max() + 1
    y_min, y_max = z[:, 1].min() - 1, z[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = model.decision_function(grid).reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, zz, levels=25, cmap="coolwarm", alpha=0.35)
    plt.contour(xx, yy, zz, levels=[0], colors="black", linewidths=1.2)
    plt.scatter(z[:, 0], z[:, 1], c=y_train, cmap="coolwarm", edgecolors="black", s=22, alpha=0.75)
    plt.xlabel(f"Standardized {selected[0]}")
    plt.ylabel(f"Standardized {selected[1]}")
    plt.title(f"SVM {kernel.upper()} Decision Boundary (2-feature illustration)")
    plt.tight_layout()
    out = Path(__file__).resolve().parent / "decision_boundary.png"
    plt.savefig(out, dpi=160)
    print(f"Decision boundary saved to: {out}")


def main():
    data, target, path = load_data()
    data = data.drop_duplicates().dropna(subset=[target]).copy()
    y_raw = data.pop(target).astype(str).str.strip()
    if y_raw.nunique() != 2:
        raise ValueError(f"SVM requires exactly two target classes; found {y_raw.nunique()}.")
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    ids = [c for c in data.columns if c.lower().replace(" ", "_") in
           {"customerid", "customer_id", "row_number", "surname", "id"}]
    X = data.drop(columns=ids).replace(r"^\s*$", np.nan, regex=True)
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()

    prep = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    pipeline = Pipeline([("preprocess", prep), ("svm", SVC(probability=True, class_weight="balanced"))])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    search = GridSearchCV(
        pipeline,
        {"svm__kernel": ["linear", "rbf"], "svm__C": [0.1, 1, 10],
         "svm__gamma": ["scale", "auto"]},
        scoring="roc_auc", cv=5, n_jobs=-1, refit=True
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    print(f"Dataset: {path.name} | Rows: {len(X)} | Features: {X.shape[1]}")
    print(f"Target: {target} | Classes: {list(encoder.classes_)}")
    print(f"Best parameters: {search.best_params_}")
    print(f"Best 5-fold CV ROC-AUC: {search.best_score_:.4f}")
    print(f"Test accuracy: {accuracy_score(y_test, pred):.4f}")
    print(f"Test precision: {precision_score(y_test, pred, zero_division=0):.4f}")
    print(f"Test recall: {recall_score(y_test, pred, zero_division=0):.4f}")
    print(f"Test ROC-AUC: {roc_auc_score(y_test, prob):.4f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, pred))
    print("\nClassification report:")
    print(classification_report(y_test, pred, target_names=[str(c) for c in encoder.classes_], zero_division=0))

    RocCurveDisplay.from_predictions(y_test, prob)
    plt.title("SVM – ROC Curve")
    plt.tight_layout()
    roc_path = Path(__file__).resolve().parent / "roc_curve.png"
    plt.savefig(roc_path, dpi=160)
    print(f"ROC curve saved to: {roc_path}")

    best = search.best_params_
    plot_boundary(
        X_train, y_train, numeric,
        kernel=best["svm__kernel"], c_value=best["svm__C"], gamma=best["svm__gamma"]
    )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
