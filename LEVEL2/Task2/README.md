# Level 2 – Task 2: Decision Tree Classifier

## Dataset
Uses the supplied Codveda archive file `1) iris.csv`. Copy it into this task's `Data/` folder and rename it to `iris.csv`.

- 150 flower samples
- Four numeric measurements
- `species` is the classification target (setosa, versicolor, virginica)

## Steps
1. Loads the local Iris CSV and separates measurements from the species target.
2. Creates a stratified 80/20 train/test split.
3. Uses 5-fold cross-validation on the training set to tune the tree.
4. Controls overfitting using tree depth, leaf size, and cost-complexity pruning.
5. Reports accuracy, confusion matrix, precision, recall, F1, and feature importances.
6. Saves `decision_tree.png`.

## Folder structure
```
Task2/
├── Data/
│   └── iris.csv
├── Decision_tree.py
└── README.md
```

## Run
```bash
python Decision_tree.py
```

Install dependencies from the repository root: `pip install -r LEVEL2/requirements.txt`.

**Internship:** Codveda Technologies  
**Level:** 2  
**Task:** 2 – Decision Tree Classifier
