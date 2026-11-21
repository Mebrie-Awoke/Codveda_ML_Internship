# Level 2 – Task 1: Logistic Regression

## Overview
Train a Logistic Regression model to classify whether a customer will churn.

## Dataset
Use the churn CSV supplied with the Codveda internship. Place the file in this folder:

```
Data/
└── churn.csv
```

The script automatically selects the largest CSV in `Data/`, which allows the larger 80% churn file to be used when both supplied churn files are present. The target column should be named `Churn` (common alternatives such as `Exited` and `Attrition` are also detected). The target must contain exactly two classes.

## Steps Performed
1. Loads the churn dataset and removes duplicate rows and rows without a target.
2. Separates the target from the input features and removes common identifier columns.
3. Splits the data into stratified training and testing sets.
4. Imputes missing values, scales numeric features, and one-hot encodes categorical features.
5. Fits Logistic Regression with class balancing.
6. Evaluates accuracy, confusion matrix, classification report, and ROC-AUC.
7. Displays coefficients and odds ratios and saves an ROC curve.

All preprocessing is fitted inside a training pipeline to avoid data leakage.

## Run
From this directory:

```bash
python Logistic_regression.py
```

Install dependencies from the repository root with `pip install -r LEVEL2/requirements.txt`.

## Understanding the output
- **Coefficient:** positive values increase the model's log-odds for the encoded positive class; negative values decrease them.
- **Odds ratio:** `exp(coefficient)`; values above 1 indicate higher odds and values below 1 indicate lower odds, holding other features constant.
- **ROC-AUC:** measures how well the model ranks positive examples above negative examples. It is not the same as accuracy.

The positive class is the class encoded as 1 by scikit-learn's label encoder. Check the dataset's target values when interpreting the direction.

**Internship:** Codveda Technologies  
**Level:** 2  
**Task:** 1 – Logistic Regression
