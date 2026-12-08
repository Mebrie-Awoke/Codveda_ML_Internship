# Level 3 – Advanced Machine Learning

This level implements the three advanced tasks listed in the Codveda Machine Learning assignment.

## Tasks

| Task | Topic | Dataset |
|---|---|---|
| Task 1 | Random Forest Classifier | Supplied customer churn dataset (2,666-row training CSV) |
| Task 2 | Support Vector Machine (SVM) | Supplied customer churn dataset (binary classification) |
| Task 3 | Feed-forward Neural Network | MNIST handwritten digit dataset (downloaded by Keras) |

## Structure

```
LEVEL3/
├── Task1/
│   ├── Data/
│   ├── Random_forest.py
│   └── README.md
├── Task2/
│   ├── Data/
│   ├── SVM_classifier.py
│   └── README.md
├── Task3/
│   ├── Data/
│   ├── Neural_network.py
│   └── README.md
└── requirements.txt
```

## Setup

Use Python 3.10–3.12. From the repository root:

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r LEVEL3/requirements.txt
```

On Linux/macOS, activate with `source .venv/bin/activate`.

For Tasks 1 and 2, copy the supplied `churn-bigml-80.csv` into each task's `Data/` folder. The CSV is not committed to the repository. Task 3 downloads MNIST automatically through TensorFlow/Keras on its first run.

Run each script from its own task folder:

```bash
python Random_forest.py
python SVM_classifier.py
python Neural_network.py
```

See each task README for details and expected outputs.

**Internship:** Codveda Technologies  
**Level:** 3 – Advanced
