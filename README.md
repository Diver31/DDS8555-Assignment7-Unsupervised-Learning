# DDS8555 Assignment 7 - Unsupervised Learning

**Author:** Hyrum Prince  
**Course:** DDS 8555: Predictive Analytics  
**Professor:** Dr. Alexander Watt  
**Date:** August 30, 2026

This repository contains the final Assignment 7 analysis covering the Chapter 12 conceptual and applied exercises plus PCA, k-means, and hierarchical clustering of the Wine Dataset for Clustering.

## Verified Wine Results

- Data: **178 observations x 13 variables**
- Missing values: **0**
- PCA components required to retain at least 80% variance: **5**
- Cumulative variance retained by five components: **0.8016**
- Selected k-means solution: **k = 3**
- k = 3 silhouette: **0.3691**
- k-means cluster sizes: **[65, 51, 62]**
- Ward hierarchical silhouette at 3 clusters: **0.3468**
- K-means vs Ward adjusted Rand index: **0.8266**
- K-means mean stability ARI across 100 seeds: **0.9951**

## Files

- `PrinceH_DDS8555-7.ipynb` - final executed notebook with tables, figures, diagnostics, and references.
- `PrinceH_DDS8555-7.py` - standalone Python workflow.
- `wine-clustering.csv` - supplied Kaggle clustering data.
- `USArrests.csv` - local copy of the Chapter 12 applied-exercise data.
- PCA, k-means, hierarchical clustering, and dendrogram figures.
- CSV tables containing exact model-selection and diagnostic values.
- `diagnostics.json` - reconciliation and integrity values.

The notebook is the primary submission artifact. Supporting PNG/CSV files make the repository easy to inspect without rerunning the analysis.
