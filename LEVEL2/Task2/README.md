# Level 2 – Task 2: Decision Tree Classifier

## Overview
Build a Decision Tree classifier to predict the species of an Iris flower.

## Dataset
Scikit-learn's built-in Iris dataset:
- 150 samples
- 4 numeric features: sepal length, sepal width, petal length, and petal width
- 3 classes: setosa, versicolor, and virginica

No separate download is required.

## Steps Performed
1. Loaded the Iris dataset.
2. Split the data into stratified training and testing sets.
3. Used cross-validation on the training set to select tree settings.
4. Controlled overfitting using maximum depth, minimum leaf size, and cost-complexity pruning (`ccp_alpha`).
5. Evaluated the selected model using accuracy, confusion matrix, and precision/recall/F1.
6. Displayed feature importances and saved a tree visualization.

## Run
From this directory:

```bash
python Decision_tree.py
```

Install dependencies from the repository root with `pip install -r LEVEL2/requirements.txt`.

## Output
The script prints the best parameters and test metrics. It saves the visualization as `decision_tree.png`.

**Internship:** Codveda Technologies  
**Level:** 2  
**Task:** 2 – Decision Tree Classifier
