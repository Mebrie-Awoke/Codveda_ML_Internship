# Level 1 – Task 1: Data Preprocessing

## Overview
Preprocess stock market data for machine learning using Python, Pandas, and Scikit-learn.

## Dataset
- 497,472 rows and 7 columns
- 505 stock symbols
- Date range: 2014–2017

## Steps Performed
1. Converted dates and removed rows with missing required values.
2. Extracted year, month, and day-of-week features.
3. One-hot encoded stock symbols.
4. Standardized numerical features with `StandardScaler`.
5. Split data chronologically by unique dates (80% train, 20% test).
6. Fit preprocessing transformations on training data only.

## Target
The current script uses the same-day `close` price as a demonstration target. This is suitable for demonstrating preprocessing, but it is **not a leakage-safe forecasting setup** because same-day high/low prices may not be known before the close. A forecasting model should use a future target (for example, next-day close) and only information available at prediction time.

## Run
Install dependencies:

```bash
pip install pandas numpy scipy scikit-learn
```

From this directory, run:

```bash
python Data_preprocess.py
```

## Output
Generated files are saved in `processed/`:
- `X_train.npz`, `X_test.npz`
- `y_train.csv`, `y_test.csv`
- `feature_names.csv`

**Internship:** Codveda Technologies  
**Level:** 1  
**Task:** 1 – Data Preprocessing
