# Level 2 – Task 3: K-Means Clustering

## Overview
Apply K-Means, an unsupervised learning algorithm, to group Iris flowers based on their measurements without using the species labels during clustering.

## Dataset
Scikit-learn's built-in Iris dataset:
- 150 samples
- 4 numeric measurements
- Species labels are not used to train or select clusters

No separate download is required.

## Steps Performed
1. Loaded the four Iris measurement features.
2. Standardized the features because K-Means uses distances.
3. Calculated inertia for cluster counts from 1 to 10 and plotted the elbow curve.
4. Calculated silhouette scores for 2 to 10 clusters.
5. Selected the cluster count with the highest silhouette score.
6. Summarized cluster sizes and feature means.
7. Used PCA to visualize the four-dimensional observations in two dimensions.

## Run
From this directory:

```bash
python KMeans_clustering.py
```

Install dependencies from the repository root with `pip install -r LEVEL2/requirements.txt`.

## Output
The script prints inertia and silhouette scores, selected cluster count, cluster sizes, and cluster feature profiles. It saves:
- `elbow_method.png`
- `clusters_pca.png`

K-Means cluster IDs are arbitrary identifiers, not species names. PCA is used only for visualization; clustering is performed on all four standardized features.

**Internship:** Codveda Technologies  
**Level:** 2  
**Task:** 3 – K-Means Clustering
