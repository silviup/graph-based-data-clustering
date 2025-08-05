# Reaction-Diffusion Clustering Implementation

This repository contains a Python implementation of reaction-diffusion based clustering algorithms along with comparison scripts for evaluating performance against traditional clustering methods.

## Overview

The project implements a clustering approach based on reaction-diffusion equations, which combines:
- **Reaction terms**: Non-linear dynamics that drive cluster formation
- **Diffusion terms**: Spatial smoothing based on graph Laplacian
- **Graph-based connectivity**: k-nearest neighbor graphs with Gaussian weights

## Files Description

### Core Implementation

#### `metrics_rd_clustering.py`
Main evaluation script that compares three clustering methods:
- **Reaction-Diffusion (RD)**: Novel method using reaction-diffusion dynamics
- **K-means**: Standard centroid-based clustering
- **Spectral**: Graph-based spectral clustering

**Key Functions:**
- `reaction(u, beta, alpha)`: Implements the reaction term β·u·(1-u)·(u-α)
- `build_graph(X, k)`: Creates k-NN graph with Gaussian weights
- `init_u(X, C, scheme)`: Initializes cluster probabilities using various schemes
- `rd_labels(X, ...)`: Main RD clustering algorithm
- `spectral_labels(X, ...)`: Spectral clustering implementation

**Performance Metrics:**
- Adjusted Rand Index (ARI)
- Normalized Mutual Information (NMI)
- Execution time (milliseconds)

#### `conf_figures.py`
Generates visualizations for the reaction-diffusion clustering:
- **Energy decay plot**: Shows convergence behavior over iterations
- **Cluster visualization**: 2D PCA projection of clustering results

#### `clusters.py`
Creates comparison visualizations between k-means and spectral clustering on the Iris dataset using PCA projections.

## Algorithm Details

### Reaction-Diffusion Dynamics

The algorithm evolves cluster membership probabilities U according to:
```
∂U/∂t = D·∇²U + F(U)
```

Where:
- `D`: Diffusion coefficient
- `∇²`: Graph Laplacian operator
- `F(U)`: Reaction term encouraging cluster formation

### Implementation Scheme

1. **Graph Construction**: Build k-NN graph with Gaussian edge weights
2. **Initialization**: Set initial cluster probabilities using spectral/k-means soft assignment
3. **Iterative Updates**: Solve reaction-diffusion equation using implicit Euler scheme
4. **Label Assignment**: Extract final clusters from converged probability matrix

### Parameters

- `k`: Number of nearest neighbors (default: 22 for RD, 10 for spectral)
- `D`: Diffusion coefficient (default: 0.2)
- `dt`: Time step (default: 0.1)
- `K`: Number of iterations (default: 50)
- `C`: Number of clusters (default: 3)
- `beta`: Reaction strength (default: 20.0)
- `alpha`: Reaction threshold (default: 0.5)

## Usage

### Running Performance Comparison
```bash
python metrics_rd_clustering.py
```
Output shows mean±std for ARI, NMI, and execution time across 100 runs on Iris dataset.

### Generating Figures
```bash
python conf_figures.py      # Creates energy_decay.pdf and rd_clusters.pdf
python clusters.py          # Creates kmeans_clusters.pdf and spectral_clusters.pdf
```

## Dependencies

- [numpy](https://numpy.org/doc/stable/) - Fundamental package for scientific computing
- [scikit-learn](https://scikit-learn.org/stable/user_guide.html) - Machine learning library for clustering, metrics, and preprocessing
- [scipy](https://docs.scipy.org/doc/scipy/) - Scientific computing library for sparse matrices and linear algebra
- [matplotlib](https://matplotlib.org/stable/users/index.html) - Plotting library for generating visualizations
- time

## Dataset

The implementation is tested on the Iris dataset (150 samples, 4 features, 3 classes), which serves as a standard benchmark for clustering algorithms.

## Key Features

- **Caching mechanism**: Optimizes repeated computations using global cache
- **Multiple initialization schemes**: k-means, spectral, Dirichlet, GMM
- **Implicit time stepping**: Ensures numerical stability
- **Comprehensive evaluation**: Statistical analysis across multiple runs
- **Visualization tools**: Energy convergence and cluster quality plots

## Mathematical Foundation

The reaction term `β·u·(1-u)·(u-α)` creates a bistable system that:
- Drives values toward 0 or 1 (cluster assignment)
- Has unstable equilibrium at α = 0.5
- Strength controlled by β parameter

The diffusion term smooths assignments based on graph connectivity, ensuring spatially coherent clusters.
