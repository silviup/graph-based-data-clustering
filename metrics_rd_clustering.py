import numpy as np
import time
from sklearn import datasets
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import pairwise_distances
from sklearn.mixture import GaussianMixture
from scipy.sparse.linalg import eigsh, cg
from scipy.sparse import identity

my_cache = {}

def reaction(u, beta=20.0, alpha=0.5):
    # if 'reaction' not in my_cache:
    my_cache['reaction'] = beta * u * (1 - u) * (u - alpha)
    return my_cache['reaction']
    # return u-u**3

def build_graph(X, k=10):
    if 'weights' not in my_cache:
        dist = kneighbors_graph(X, k, mode="distance", include_self=False).toarray()
        sigma = np.median(pairwise_distances(X))
        W = np.exp(-(dist ** 2) / sigma**2)
        W[dist == 0] = 0
        W = 0.5 * (W + W.T)
        my_cache['weights'] = W
    return my_cache['weights']

def init_u(X, C=3, scheme="kmeans_soft", L=None, tau=1.0):
    if 'initu' not in my_cache:
        n = X.shape[0]
        if scheme == "kmeans_soft":
            km = KMeans(n_clusters=C, n_init=10).fit(X)
            d2 = km.transform(X)        # squared distances to centroids
            U = np.exp(-d2 / tau)
        elif scheme == "spectral_soft":
            if L is None:
                raise ValueError("Need L for spectral initialisation")
            _, V = eigsh(L, k=C, which="SM")
            km = KMeans(n_clusters=C, n_init=10).fit(V)
            U = np.eye(C)[km.labels_] + 0.05 * np.random.rand(n, C)  # small noise
        elif scheme == "dirichlet":
            U = np.random.dirichlet([0.1] * C, size=n)
        elif scheme == "gmm":
            gmm = GaussianMixture(n_components=C, covariance_type="diag").fit(X)
            U = gmm.predict_proba(X)
        else:
            raise ValueError("Unknown scheme")

        U /= U.sum(1, keepdims=True)
        my_cache['initu'] = U
    return my_cache['initu']

def laplacian_symmetric(W):
    D = np.diag(W.sum(axis=1))
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(D.diagonal(), 1e-12)))
    return np.eye(W.shape[0]) - D_inv_sqrt @ W @ D_inv_sqrt

def laplacian_unnormalised(W):
    if 'laplacian' not in my_cache:
        D = np.diag(W.sum(axis=1))
        my_cache['laplacian'] = D - W
    return my_cache['laplacian']

def rd_labels(X, k=22, D=0.2, dt=0.1, K=50, C=3):
    W = build_graph(X, k)
    L = laplacian_unnormalised(W)
    n = X.shape[0]
    U = init_u(X, C, scheme="spectral_soft", L=L)
    I = identity(n)
    for _ in range(K):
        F = reaction(U)
        for c in range(C):
            b = U[:, c] + dt * F[:, c]
            A_sys = I + dt * D * L
            U[:, c], _ = cg(A_sys, b, maxiter=200)
        U = np.clip(U, 0, None)
        U /= U.sum(1, keepdims=True)
    return U.argmax(1)


def spectral_labels(X, k=10, C=3):
    W = build_graph(X, k)
    D = np.diag(W.sum(1))
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(D.diagonal(), 1e-12)))
    L_sym = np.eye(W.shape[0]) - D_inv_sqrt @ W @ D_inv_sqrt
    _, eigvecs = eigsh(L_sym, k=C, which="SM")
    return KMeans(n_clusters=C, n_init=10).fit_predict(eigvecs)

def main():
    iris = datasets.load_iris()
    X, y_true = iris.data, iris.target
    runs = 100

    stats = {"rd": [], "kmeans": [], "spectral": []}
    times = {"rd": [], "kmeans": [], "spectral": []}

    for _ in range(runs):
        # RD
        t0 = time.time()
        y_rd = rd_labels(X)
        times["rd"].append((time.time() - t0) * 1000)
        stats["rd"].append((adjusted_rand_score(y_true, y_rd),
                            normalized_mutual_info_score(y_true, y_rd)))

        # k-means
        t0 = time.time()
        y_km = KMeans(n_clusters=3, n_init=10).fit_predict(X)
        times["kmeans"].append((time.time() - t0) * 1000)
        stats["kmeans"].append((adjusted_rand_score(y_true, y_km),
                                normalized_mutual_info_score(y_true, y_km)))

        # Spectral
        t0 = time.time()
        y_sp = spectral_labels(X)
        times["spectral"].append((time.time() - t0) * 1000)
        stats["spectral"].append((adjusted_rand_score(y_true, y_sp),
                                  normalized_mutual_info_score(y_true, y_sp)))

    def summary(name):
        aris = [s[0] for s in stats[name]]
        nmis = [s[1] for s in stats[name]]
        tms  = times[name]
        return (np.mean(aris), np.std(aris),
                np.mean(nmis), np.std(nmis),
                np.mean(tms),  np.std(tms))

    for method in ("kmeans", "spectral", "rd"):
        m = summary(method)
        print(f"{method.title():<9}  ARI = {m[0]:.2f}±{m[1]:.2f}  |  "
              f"NMI = {m[2]:.2f}±{m[3]:.2f}  |  "
              f"Time = {m[4]:.1f}±{m[5]:.1f} ms")


if __name__ == "__main__":
    main()