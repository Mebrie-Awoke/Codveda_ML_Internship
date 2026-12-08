# Level 3 – Task 1: Random Forest Classifier

## Dataset
Use the supplied Codveda customer churn dataset `churn-bigml-80.csv` (2,666 records). Copy it into this task's `Data/` folder. The target is `Churn` (True/False).

## Implementation
1. Removes duplicate records and rows without a target.
2. Separates the binary churn target from customer features and removes identifier columns.
3. Imputes missing values and one-hot encodes categorical columns within a pipeline.
4. Splits data into stratified training and test sets.
5. Tunes tree count, depth, split/leaf sizes, and feature sampling with 5-fold RandomizedSearchCV.
6. Reports cross-validation macro-F1, test accuracy, confusion matrix, precision, recall, and F1.
7. Ranks features by Random Forest importance and saves `feature_importance.png`.

## Folder structure

```
Task1/
├── Data/
│   └── churn-bigml-80.csv
├── Random_forest.py
└── README.md
```

## Run

```bash
python Random_forest.py
```

Install dependencies from the repository root with `pip install -r LEVEL3/requirements.txt`.

**Internship:** Codveda Technologies  
**Level:** 3  
**Task:** 1 – Random Forest Classifier
