"""Level 2, Task 2: Decision Tree classification using the supplied Iris CSV."""
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

DATA_FILE = Path(__file__).resolve().parent / "Data" / "iris.csv"


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Iris dataset not found: {DATA_FILE}. Copy '1) iris.csv' from the supplied archive into this location."
        )

    data = pd.read_csv(DATA_FILE)
    data.columns = [str(column).strip() for column in data.columns]
    target = next((c for c in data.columns if c.lower() == "species"), None)
    if target is None:
        raise ValueError(f"Expected a 'species' target column. Found: {list(data.columns)}")

    X = data.drop(columns=[target]).apply(pd.to_numeric, errors="raise")
    y = LabelEncoder().fit_transform(data[target].astype(str).str.strip())
    class_names = LabelEncoder().fit(data[target].astype(str).str.strip()).classes_.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    search = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid={
            "criterion": ["gini", "entropy"],
            "max_depth": [2, 3, 4, None],
            "min_samples_leaf": [1, 2, 4],
            "ccp_alpha": [0.0, 0.001, 0.01],
        },
        scoring="f1_macro", cv=5, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    predictions = model.predict(X_test)

    print(f"Dataset: {DATA_FILE.name} ({len(data)} rows)")
    print(f"Training rows: {len(X_train)} | Testing rows: {len(X_test)}")
    print(f"Best parameters: {search.best_params_}")
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=class_names, zero_division=0))
    print("\nFeature importances:")
    for name, importance in sorted(zip(X.columns, model.feature_importances_), key=lambda item: item[1], reverse=True):
        print(f"{name}: {importance:.4f}")

    plt.figure(figsize=(16, 9))
    plot_tree(model, feature_names=list(X.columns), class_names=class_names, filled=True, rounded=True, fontsize=9)
    plt.title("Pruned Decision Tree – Iris Classification")
    plt.tight_layout()
    output = Path(__file__).resolve().parent / "decision_tree.png"
    plt.savefig(output, dpi=160)
    print(f"\nTree visualization saved to: {output}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
