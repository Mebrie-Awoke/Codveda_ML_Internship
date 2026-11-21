"""Level 2, Task 2: Decision Tree classification on the Iris dataset."""
from pathlib import Path
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree


def main():
    iris = load_iris(as_frame=True)
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Search pruning strength and tree depth using training data only.
    base_tree = DecisionTreeClassifier(random_state=42)
    search = GridSearchCV(
        base_tree,
        param_grid={
            "criterion": ["gini", "entropy"],
            "max_depth": [2, 3, 4, None],
            "min_samples_leaf": [1, 2, 4],
            "ccp_alpha": [0.0, 0.001, 0.01],
        },
        scoring="f1_macro",
        cv=5,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    predictions = model.predict(X_test)

    print("Dataset: Iris")
    print(f"Training rows: {len(X_train)} | Testing rows: {len(X_test)}")
    print(f"Best parameters: {search.best_params_}")
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print("\nClassification report:")
    print(classification_report(
        y_test, predictions, target_names=iris.target_names, zero_division=0
    ))
    print("\nFeature importances:")
    for name, importance in sorted(
        zip(X.columns, model.feature_importances_),
        key=lambda item: item[1], reverse=True
    ):
        print(f"{name}: {importance:.4f}")

    plt.figure(figsize=(16, 9))
    plot_tree(
        model, feature_names=list(X.columns),
        class_names=list(iris.target_names),
        filled=True, rounded=True, fontsize=9
    )
    plt.title("Pruned Decision Tree – Iris Classification")
    plt.tight_layout()
    output = Path(__file__).resolve().parent / "decision_tree.png"
    plt.savefig(output, dpi=160)
    print(f"\nTree visualization saved to: {output}")


if __name__ == "__main__":
    main()
