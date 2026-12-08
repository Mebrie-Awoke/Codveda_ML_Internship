# Level 3 – Task 2: Support Vector Machine (SVM)

## Dataset
Use the supplied Codveda customer churn dataset `churn-bigml-80.csv` (2,666 records). Copy it into this task's `Data/` folder. The target is binary: `Churn` (True/False).

## Implementation
1. Preprocesses numeric and categorical customer features in a leakage-safe pipeline.
2. Uses a stratified 80/20 train/test split.
3. Compares linear and RBF SVM kernels and tunes C and gamma using 5-fold cross-validation.
4. Reports accuracy, precision, recall, confusion matrix, classification report, and ROC-AUC.
5. Saves an ROC curve as `roc_curve.png`.
6. Saves a 2D decision-boundary illustration using two numeric features. The full-feature model is used for evaluation; the 2D chart is illustrative.

## Folder structure

```
Task2/
├── Data/
│   └── churn-bigml-80.csv
├── SVM_classifier.py
└── README.md
```

## Run

```bash
python SVM_classifier.py
```

Install dependencies from the repository root with `pip install -r LEVEL3/requirements.txt`.

**Internship:** Codveda Technologies  
**Level:** 3  
**Task:** 2 – Support Vector Machine
