# Level 2 – Task 3: K-Means Clustering

## Dataset
Uses the supplied Codveda archive file `1) iris.csv`. Copy it into this task's `Data/` folder and rename it to `iris.csv`.

K-Means uses only the four numeric flower measurements. The `species` column is intentionally excluded from clustering and is not used to choose the clusters.

## Steps
1. Loads the local Iris CSV and selects its numeric measurement columns.
2. Standardizes measurements so features are comparable in distance calculations.
3. Calculates inertia for k=1–10 and saves the elbow plot.
4. Calculates silhouette scores for k=2–10 and selects the highest-scoring k.
5. Reports cluster sizes and average measurements in their original units.
6. Uses PCA only to visualize the clusters in two dimensions.

## Folder structure
```
Task3/
├── Data/
│   └── iris.csv
├── KMeans_clustering.py
└── README.md
```

## Run
```bash
python KMeans_clustering.py
```

Install dependencies from the repository root: `pip install -r LEVEL2/requirements.txt`.

**Internship:** Codveda Technologies  
**Level:** 2  
**Task:** 3 – K-Means Clustering
