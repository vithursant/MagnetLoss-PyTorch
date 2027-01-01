import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans


# Visualization
def moving_average(a, n=3):
    # Adapted from http://stackoverflow.com/questions/14313510/does-numpy-have-a-function-for-calculating-moving-average
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n


def plot_smooth(history, path, window=100, ylabel='magnet loss'):
    """Plot a raw curve and its moving average and save it to ``path``."""
    history = np.asarray(history, dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history, color='#9ecae1', linewidth=0.6, label='batch')
    if len(history) >= window:
        ax.plot(np.arange(window - 1, len(history)), moving_average(history, window),
                color='#08519c', linewidth=1.5, label=f'moving average ({window})')
    ax.set_xlabel('iteration')
    ax.set_ylabel(ylabel)
    ax.legend()
    fig.tight_layout()
    _savefig(fig, path)


def plot_embedding(X, y, path, title=None, max_points=10000):
    """Scatter plot of a 2-D embedding colored by class, saved to ``path``."""
    X = np.asarray(X)[:max_points]
    y = np.asarray(y)[:max_points]
    if X.shape[1] != 2:
        raise ValueError("plot_embedding expects a 2-D embedding")
    fig, ax = plt.subplots(figsize=(6, 6))
    cmap = plt.get_cmap('tab10')
    for i, c in enumerate(np.unique(y)):
        mask = y == c
        ax.scatter(X[mask, 0], X[mask, 1], s=2, color=cmap(i % 10), label=str(c), alpha=0.6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(markerscale=5, loc='best', fontsize=8)
    if title is not None:
        ax.set_title(title)
    fig.tight_layout()
    _savefig(fig, path)


def _savefig(fig, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


# Evaluation
def compute_rand_index(emb, labels):
    """
    https://en.wikipedia.org/wiki/Rand_index
    """
    labels = np.asarray(labels)
    n = len(emb)
    k = np.unique(labels).size

    emb_labels = KMeans(n_clusters=k, n_init=10).fit_predict(emb)

    emb_same = emb_labels[:, None] == emb_labels[None, :]
    gt_same = labels[:, None] == labels[None, :]
    iu = np.triu_indices(n, 1)
    agreements = np.sum(emb_same[iu] == gt_same[iu])
    return float(agreements) / (n * (n - 1) / 2)


def unsupervised_clustering_accuracy(emb, labels):
    """Accuracy of k-means clusters of ``emb`` under the best one-to-one
    matching of clusters to labels."""
    labels = np.asarray(labels)
    classes, label_idx = np.unique(labels, return_inverse=True)
    k = classes.size
    emb_labels = KMeans(n_clusters=k, max_iter=35, n_init=15).fit(emb).labels_
    G = np.zeros((k, k))
    np.add.at(G, (emb_labels, label_idx), 1)
    rows, cols = linear_sum_assignment(-G)
    return G[rows, cols].sum() / float(len(labels))
