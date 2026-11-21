"""Level 2, Task 3: K-Means clustering on the Iris dataset."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def main():
    iris = load_iris(as_frame=True)
    X = iris.data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k_values = range(1, 11)
    inertias = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(X_scaled)
        inertias.append(model.inertia_)

    # Silhouette score is defined only when there are 2..n-1 clusters.
    silhouette_scores = {}
    for k in range(2, 11):
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_scaled)
        silhouette_scores[k] = silhouette_score(X_scaled, labels)

    best_k = max(silhouette_scores, key=silhouette_scores.get)
    final_model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    clusters = final_model.fit_predict(X_scaled)

    print("Dataset: Iris (150 samples, 4 features)")
    print("\nElbow data:")
    for k, inertia in zip(k_values, inertias):
        print(f"k={k}: inertia={inertia:.3f}")
    print("\nSilhouette scores:")
    for k, score in silhouette_scores.items():
        print(f"k={k}: {score:.4f}")
    print(f"\nSelected k by highest silhouette score: {best_k}")

    clustered = X.copy()
    clustered["cluster"] = clusters
    print("\nCluster profiles (means in original feature units):")
    print(clustered.groupby("cluster").mean().round(2).to_string())
    print("\nCluster sizes:")
    print(clustered["cluster"].value_counts().sort_index().to_string())

    output_dir = Path(__file__).resolve().parent
    plt.figure(figsize=(8, 5))
    plt.plot(list(k_values), inertias, marker="o")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Inertia")
    plt.title("K-Means Elbow Method – Iris")
    plt.xticks(list(k_values))
    plt.tight_layout()
    plt.savefig(output_dir / "elbow_method.png", dpi=150)

    # PCA is used only to display the four-dimensional clusters in 2D.
    pca = PCA(n_components=2, random_state=42)
    points_2d = pca.fit_transform(X_scaled)
    plt.figure(figsize=(8, 5))
    scatter = plt.scatter(
        points_2d[:, 0], points_2d[:, 1], c=clusters, cmap="viridis", s=35
    )
    plt.xlabel("Principal component 1")
    plt.ylabel("Principal component 2")
    plt.title(f"K-Means Clusters (k={best_k}) – PCA view")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(output_dir / "clusters_pca.png", dpi=150)

    print(f"\nCharts saved in: {output_dir}")


if __name__ == "__main__":
    main()
