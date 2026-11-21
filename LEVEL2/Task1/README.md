# Level 2 – Task 1: Logistic Regression

## Dataset
Uses the supplied Codveda archive file `churn-bigml-80.csv` (2,666 rows, 20 columns). Copy it into this task's `Data/` folder. The target column is `Churn` (True/False).

## Steps
1. Loads the local customer churn CSV.
2. Removes duplicate rows and rows with a missing target.
3. Separates `Churn` from the input features and removes identifier-like columns.
4. Creates a stratified 80/20 train/test split.
5. Imputes missing values, scales numeric features, and one-hot encodes categorical features within a training pipeline.
6. Fits class-balanced Logistic Regression.
7. Reports accuracy, confusion matrix, classification report, ROC-AUC, coefficients, and odds ratios.
8. Saves `roc_curve.png`.

## Folder structure
```
Task1/
├── Data/
│   └── churn-bigml-80.csv
├── Logistic_regression.py
└── README.md
```

## Run
```bash
python Logistic_regression.py
```

Install dependencies from the repository root: `pip install -r LEVEL2/requirements.txt`.

**Internship:** Codveda Technologies  
**Level:** 2  
**Task:** 1 – Logistic Regression
