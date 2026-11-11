# Level 1 – Task 3: K-Nearest Neighbors (KNN) Classifier

## Overview
Implement a KNN classification model to group houses into low, medium, and high value categories using the supplied housing dataset.

## Dataset
- File: `Data/4) house Prediction Data Set.csv`
- 506 records and 13 input features
- Target: `MEDV` (median house value, in thousands of US dollars)

Since MEDV is continuous, it is divided into three value groups using the one-third and two-thirds quantiles of the training target. The test data uses the same boundaries.

## Steps Performed
1. Loaded and cleaned the dataset.
2. Separated the input features and target.
3. Split the data into 80% training and 20% testing sets.
4. Converted house values into low, medium, and high categories.
5. Imputed missing feature values and standardized the features.
6. Trained a KNN classifier with 5 neighbors.
7. Evaluated the model using accuracy, confusion matrix, and classification report.

## Run
Install dependencies:

```bash
pip install pandas numpy scikit-learn
```

From this directory, run:

```bash
python KNN_classifier.py
```

## Output
The script displays the class boundaries, accuracy, confusion matrix, and precision, recall, and F1-score for each class.

**Note:** This task converts a regression target into categories to demonstrate classification. It is not a direct prediction of exact house prices.

**Internship:** Codveda Technologies  
**Level:** 1  
**Task:** 3 – KNN Classifier
