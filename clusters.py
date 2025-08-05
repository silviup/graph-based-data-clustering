"""
extra_cluster_figures.py
Genereaza figurile pentru compararea k-means si spectral clustering pe Iris dataset.
  (1) k-means           → kmeans_clusters.pdf
  (2) spectral clustering → spectral_clusters.pdf
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import pairwise_distances
from scipy.sparse.linalg import eigsh

def build_graph(X, k=10):
    # step 1: k-NN distances
    dist = kneighbors_graph(X, k, mode="distance", include_self=False).toarray()
    # step 2: Gaussian weights (set non-connected entries to 0)
    sigma = np.median(pairwise_distances(X))
    W = np.exp(-(dist ** 2) / sigma**2)
    W[dist == 0] = 0        # zero where no edge
    # symmetrise
    W = 0.5 * (W + W.T)
    return W


def spectral_labels(X, k=10, C=3):
    W = build_graph(X, k)
    D = np.diag(W.sum(1))
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(D.diagonal(), 1e-12)))
    L_sym = np.eye(W.shape[0]) - D_inv_sqrt @ W @ D_inv_sqrt
    _, eigvecs = eigsh(L_sym, k=C, which="SM")         # smallest eigenpairs
    return KMeans(n_clusters=C, n_init=10).fit_predict(eigvecs)


iris = datasets.load_iris()
X, y_true = iris.data, iris.target

Z = PCA(n_components=2).fit_transform(X)        # 2-D for plotting

labels_km = KMeans(n_clusters=3, n_init=10).fit_predict(X)
labels_sp = spectral_labels(X)

print(labels_km)

def scatter(Z, labels, title, fname):
    plt.figure()
    plt.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab10")
    plt.title(title)
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.tight_layout()
    plt.savefig(fname)
    print(f"Saved {fname}")


scatter(Z, labels_km, "k-means clusters (PCA view)", "kmeans_clusters.pdf")
scatter(Z, labels_sp, "Spectral clusters (PCA view)", "spectral_clusters.pdf")