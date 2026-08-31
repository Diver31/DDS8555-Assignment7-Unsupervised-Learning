"""
DDS 8555 Assignment 7: Build & Evaluate Unsupervised Learning Models
Hyrum Prince
National University
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.stats import chi2, zscore
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
)

RANDOM_STATE = 42

def applied_question_9(path="USArrests.csv"):
    arrests = pd.read_csv(path).set_index("State")

    raw_Z = linkage(arrests.values, method="complete", metric="euclidean")
    raw_labels = fcluster(raw_Z, t=3, criterion="maxclust")

    scaled = StandardScaler().fit_transform(arrests)
    scaled_Z = linkage(scaled, method="complete", metric="euclidean")
    scaled_labels = fcluster(scaled_Z, t=3, criterion="maxclust")

    results = pd.DataFrame({
        "State": arrests.index,
        "Unscaled_Cluster": raw_labels,
        "Scaled_Cluster": scaled_labels,
    })
    print(results)
    print("Adjusted Rand index, unscaled vs scaled:",
          adjusted_rand_score(raw_labels, scaled_labels))
    return results

def wine_analysis(path="wine-clustering.csv"):
    wine = pd.read_csv(path)
    print("Shape:", wine.shape)
    print("Missing values:", wine.isna().sum().sum())

    scaled = StandardScaler().fit_transform(wine)

    pca_all = PCA().fit(scaled)
    cumulative = np.cumsum(pca_all.explained_variance_ratio_)
    n80 = np.argmax(cumulative >= .80) + 1
    print("Components required for at least 80% variance:", n80)
    print("Cumulative variance:", cumulative[n80-1])

    pca = PCA(n_components=n80)
    scores = pca.fit_transform(scaled)

    k_rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE)
        labels = km.fit_predict(scores)
        k_rows.append({
            "k": k,
            "Inertia": km.inertia_,
            "Silhouette": silhouette_score(scores, labels),
            "Calinski_Harabasz": calinski_harabasz_score(scores, labels),
            "Davies_Bouldin": davies_bouldin_score(scores, labels),
        })
    k_results = pd.DataFrame(k_rows)
    print(k_results)

    selected_k = int(
        k_results.loc[k_results["Silhouette"].idxmax(), "k"]
    )
    final_km = KMeans(
        n_clusters=selected_k, n_init=50, random_state=RANDOM_STATE
    ).fit(scores)
    print("Selected k:", selected_k)
    print("Cluster sizes:", np.bincount(final_km.labels_))

    ward = AgglomerativeClustering(
        n_clusters=selected_k, linkage="ward", metric="euclidean"
    )
    ward_labels = ward.fit_predict(scores)
    print("Ward silhouette:", silhouette_score(scores, ward_labels))
    print("K-means vs Ward ARI:",
          adjusted_rand_score(final_km.labels_, ward_labels))

if __name__ == "__main__":
    applied_question_9()
    wine_analysis()
