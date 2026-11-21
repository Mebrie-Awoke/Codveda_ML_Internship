# Level 2 – Intermediate Machine Learning

This level contains three supervised and unsupervised machine learning tasks.

## Tasks

| Task | Topic | Dataset |
|---|---|---|
| Task 1 | Logistic Regression | Customer churn CSV supplied with the internship |
| Task 2 | Decision Tree Classifier | Iris dataset |
| Task 3 | K-Means Clustering | Iris dataset |

## Folder structure

```
LEVEL2/
├── Task1/
│   ├── Data/
│   ├── Logistic_regression.py
│   └── README.md
├── Task2/
│   ├── Decision_tree.py
│   └── README.md
└── Task3/
    ├── KMeans_clustering.py
    └── README.md
```

## Setup

From the repository root, create and activate a virtual environment, then install:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r LEVEL2/requirements.txt
```

Run each task from its own directory as described in its README. The churn CSV is not committed; place the supplied churn dataset in `LEVEL2/Task1/Data/`.

**Internship:** Codveda Technologies  
**Level:** 2 – Intermediate
