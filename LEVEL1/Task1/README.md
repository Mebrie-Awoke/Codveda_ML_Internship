# Level 1 – Task 1: Data Preprocessing

## Overview
This project focuses on preparing raw stock market data for machine learning using Python, Pandas, and Scikit-learn.

## Dataset
- **Records:** 497,472
- **Features:** 7
- **Stocks:** 505
- **Period:** 2014–2017

## Tasks Performed
1. **Data Cleaning:** Identified and handled missing values.
2. **Categorical Encoding:** Applied One-Hot Encoding to stock symbols.
3. **Feature Scaling:** Used StandardScaler to standardize numerical features.
4. **Data Splitting:** Divided the dataset into 80% training and 20% testing sets using chronological order.

## Technologies
- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy

## Project Structure
```text
Task1/
├── Data/
│   └── 2) Stock Prices Data Set.csv
├── processed/
│   ├── X_train.npz
│   ├── X_test.npz
│   ├── y_train.csv
│   ├── y_test.csv
│   └── feature_names.csv
└── Data_preprocess.py
```

## How to Run

Install dependencies:

```bash
pip install pandas numpy scipy scikit-learn
```

Run the preprocessing script:

```bash
python Data_preprocess.py
```

## Output
The processed training and testing datasets are saved in the `processed/` directory, ready for machine learning model development.

---

**Internship:** Codveda Technologies  
**Level:** 1  
**Task:** 1 – Data Preprocessing