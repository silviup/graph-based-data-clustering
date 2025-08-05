import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import pairwise_distances
from sklearn.decomposition import PCA
from scipy.sparse.linalg import cg
from scipy.sparse import identity
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from scipy.sparse.linalg import eigsh

def reaction(u, beta=20.0, alpha=0.5):
    return beta * u * (1 - u) * (u - alpha)
    # return u - u ** 3

def build_graph(X, k=10):
    """Return dense weight matrix W (n×n)."""
    # step 1: k-NN distances
    dist = kneighbors_graph(X, k, mode="distance", include_self=False).toarray()
    # step 2: Gaussian weights (set non-connected entries to 0)
    sigma = np.median(pairwise_distances(X))
    W = np.exp(-(dist ** 2) / sigma**2)
    W[dist == 0] = 0        # zero where no edge
    # symmetrise
    W = 0.5 * (W + W.T)
    return W

def init_u(X, C=3, scheme="kmeans_soft", L=None, tau=1.0):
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

    U /= U.sum(1, keepdims=True)    # ensure simplex
    return U

def rd_clustering(X, k=22, D=0.2, dt=0.1, K=50, C=3):
    W = build_graph(X, k)
    L = np.diag(W.sum(1)) - W
    n = X.shape[0]

    U = init_u(X, C, scheme="spectral_soft", L=L)

    energy = []
    I = identity(n)

    for _ in range(K):
        F = reaction(U)
        for c in range(C):
            b = U[:, c] + dt * F[:, c]
            A_sys = I + dt * D * L       # implicit diffusion
            U[:, c], _ = cg(A_sys, b, maxiter=200)
        U = np.clip(U, 0, None)
        U /= U.sum(1, keepdims=True)
        energy.append(np.sum(U * (1 - U)))  # simple energy proxy
    return U.argmax(1), energy

def main():
    iris = datasets.load_iris()
    X = iris.data
    labels, energy = rd_clustering(X)

    #  energy decay
    plt.figure()
    # plt.plot(energy)
    plt.semilogy(energy)
    plt.xlabel('Iteration')
    plt.ylabel('E(u)')
    plt.tight_layout()
    plt.savefig("energy_decay.pdf")

    #  cluster scatter
    Z = PCA(n_components=2).fit_transform(X)
    plt.figure()
    plt.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab10")
    plt.tight_layout()
    plt.title("RD clusters (PCA view)")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.savefig("rd_clusters.pdf")


if __name__ == "__main__":
    main()