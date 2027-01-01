"""
Cluster index, batch sampling and evaluation for the magnet loss.

ClusterBatchBuilder is adapted from
https://github.com/pumpikano/tf-magnet-loss/blob/master/magnet_tools.py.
"""
import numpy as np
import torch
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader


@torch.no_grad()
def compute_reps(model, dataset, batch_size=1000, device=None, num_workers=0):
    """Compute the embedding of every example of ``dataset``, in order.

    The model is put in eval mode for the pass (so batch norm and dropout do
    not perturb the cluster index) and its previous mode is restored after.
    """
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    reps = []
    for img, _ in loader:
        output, _ = model(img.to(device))
        reps.append(output.float().cpu().numpy())
    model.train(was_training)
    return np.concatenate(reps)


class ClusterBatchBuilder(object):
    """Cluster index and minibatch sampler for the magnet loss.

    Each class is split into ``k`` clusters with k-means on the current
    embedding. A batch is built by sampling a seed cluster with probability
    proportional to its mean loss, adding the ``m - 1`` nearest clusters of
    other classes (impostors), and drawing ``d`` examples uniformly from each.
    """

    def __init__(self, labels, k, m, d, seed=None):
        labels = np.asarray(labels).astype(np.int64).reshape(-1)
        # Map labels to contiguous class indexes 0..num_classes-1
        self.class_values, self.labels = np.unique(labels, return_inverse=True)
        self.num_classes = len(self.class_values)

        if m < 2:
            raise ValueError("m must be at least 2 (a seed cluster and one impostor)")
        if (self.num_classes - 1) * k < m - 1:
            raise ValueError(f"only {(self.num_classes - 1) * k} impostor clusters exist, "
                             f"cannot build batches with m = {m}")

        self.k = k
        self.m = m
        self.d = d
        self.n_clusters = self.num_classes * k
        self.rng = np.random.default_rng(seed)
        self.seed = seed

        self.centroids = None
        self.assignments = np.zeros_like(self.labels)
        self.cluster_assignments = {}
        self.cluster_sizes = np.zeros(self.n_clusters, dtype=np.int64)
        # Class index (0..num_classes-1) of each global cluster
        self.cluster_classes = np.repeat(np.arange(self.num_classes), k)

        self.example_losses = np.zeros(len(self.labels), dtype=np.float64)
        self.has_loss = np.zeros(len(self.labels), dtype=bool)
        self.cluster_losses = np.full(self.n_clusters, np.nan)

    def update_clusters(self, rep_data, max_iter=20):
        """Given the representations of the entire training set, recompute
        the clusters of every class and the cluster-to-example map."""
        rep_data = np.asarray(rep_data, dtype=np.float64)
        if self.centroids is None:
            self.centroids = np.zeros([self.n_clusters, rep_data.shape[1]])

        for c in range(self.num_classes):
            class_mask = self.labels == c
            class_examples = rep_data[class_mask]
            kmeans = KMeans(n_clusters=self.k, init='k-means++', n_init=1, max_iter=max_iter,
                            random_state=None if self.seed is None else self.seed + c)
            kmeans.fit(class_examples)

            # Save cluster centroids for finding impostor clusters
            start = self.get_cluster_ind(c, 0)
            stop = self.get_cluster_ind(c, self.k)
            self.centroids[start:stop] = kmeans.cluster_centers_

            # Update assignments with new global cluster indexes
            self.assignments[class_mask] = self.get_cluster_ind(c, kmeans.labels_)

        # Construct a map from cluster to example indexes for fast batch creation
        for cluster in range(self.n_clusters):
            self.cluster_assignments[cluster] = np.flatnonzero(self.assignments == cluster)
            self.cluster_sizes[cluster] = len(self.cluster_assignments[cluster])

        # Cluster ids now refer to new clusters: recompute every cluster loss
        # from the stored example losses under the new assignments.
        for cluster in range(self.n_clusters):
            self._update_cluster_loss(cluster)

    def _update_cluster_loss(self, cluster):
        members = self.cluster_assignments.get(cluster)
        if members is None or len(members) == 0:
            self.cluster_losses[cluster] = np.nan
            return
        measured = members[self.has_loss[members]]
        self.cluster_losses[cluster] = self.example_losses[measured].mean() if len(measured) else np.nan

    def update_losses(self, indexes, losses):
        """Store the losses of the examples in ``indexes`` and update the mean
        loss of the affected clusters."""
        if isinstance(losses, torch.Tensor):
            losses = losses.detach().cpu().numpy()
        indexes = np.asarray(indexes)

        self.example_losses[indexes] = losses
        self.has_loss[indexes] = True

        for cluster in np.unique(self.assignments[indexes]):
            self._update_cluster_loss(cluster)

    def seed_probabilities(self):
        """Probability of picking each cluster as the seed: proportional to its
        mean loss. Clusters with no measured loss yet get the average of the
        measured ones so they can still be explored; empty clusters get 0."""
        losses = self.cluster_losses.copy()
        measured = ~np.isnan(losses)
        fill = losses[measured].mean() if measured.any() else 1.0
        losses[~measured] = fill
        losses[self.cluster_sizes == 0] = 0.0
        total = losses.sum()
        if not np.isfinite(total) or total <= 0:
            losses = (self.cluster_sizes > 0).astype(np.float64)
            total = losses.sum()
        return losses / total

    def gen_batch(self):
        """Sample a batch by first sampling a seed cluster proportionally to
        the mean loss of the clusters, then finding the nearest "impostor"
        clusters of other classes, then sampling d examples uniformly from
        each cluster.

        Returns:
            batch_indexes: (m * d,) dataset indexes; cluster j occupies rows
                [j * d, (j + 1) * d).
            batch_class_inds: (m * d,) class of each example, renumbered
                0..(number of classes in the batch - 1).
        """
        seed_cluster = self.rng.choice(self.n_clusters, p=self.seed_probabilities())

        # Rank centroids by distance to the seed centroid
        sq_dists = ((self.centroids[seed_cluster] - self.centroids) ** 2).sum(axis=1)

        # Only clusters of a different class from the seed (and non-empty ones)
        sq_dists[self.cluster_classes == self.get_class_ind(seed_cluster)] = np.inf
        sq_dists[self.cluster_sizes == 0] = np.inf

        # m - 1 nearest impostor clusters, closest first, after the seed
        impostors = np.argsort(sq_dists, kind='stable')[:self.m - 1]
        clusters = np.concatenate([[seed_cluster], impostors])

        # Sample d examples uniformly from each cluster (with replacement only
        # if the cluster holds fewer than d examples)
        batch_indexes = np.empty([self.m * self.d], dtype=np.int64)
        for i, c in enumerate(clusters):
            members = self.cluster_assignments[c]
            x = self.rng.choice(members, self.d, replace=len(members) < self.d)
            batch_indexes[i * self.d:(i + 1) * self.d] = x

        # Renumber the classes present in the batch
        class_inds = self.get_class_ind(clusters)
        _, batch_class_inds = np.unique(class_inds, return_inverse=True)

        return batch_indexes, np.repeat(batch_class_inds, self.d)

    def get_cluster_ind(self, c, i):
        """Given a class index and a cluster index within the class
        return the global cluster index"""
        return c * self.k + i

    def get_class_ind(self, c):
        """Given a global cluster index return the class index."""
        return c // self.k

    def centroid_labels(self):
        """Original dataset label of each global cluster."""
        return self.class_values[self.cluster_classes]


def magnet_predict(reps, centroids, centroid_labels, variance, L=128):
    """Classify embeddings with the magnet-loss rule (Rippel et al., eq. 6).

    Each example is assigned the class with the largest share of
    ``exp(-||r - mu||^2 / (2 sigma^2))`` among its ``L`` nearest cluster
    centroids.

    Args:
        reps: (n, emb_dim) embeddings to classify.
        centroids: (n_clusters, emb_dim) cluster centroids.
        centroid_labels: (n_clusters,) label of each cluster.
        variance: sigma^2; the paper uses a running average of the batch
            estimates computed during training.
        L: number of nearest clusters to consider.

    Returns:
        (n,) predicted labels.
    """
    reps = np.asarray(reps, dtype=np.float64)
    centroids = np.asarray(centroids, dtype=np.float64)
    centroid_labels = np.asarray(centroid_labels)
    L = min(L, len(centroids))

    sq_dists = ((reps ** 2).sum(axis=1)[:, None] + (centroids ** 2).sum(axis=1)[None, :]
                - 2.0 * reps @ centroids.T).clip(min=0.0)                    # (n, C)
    nearest = np.argpartition(sq_dists, L - 1, axis=1)[:, :L]                  # (n, L)
    logits = -np.take_along_axis(sq_dists, nearest, axis=1) / (2.0 * variance)
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)

    classes, label_idx = np.unique(centroid_labels, return_inverse=True)
    scores = np.zeros((len(reps), len(classes)))
    rows = np.repeat(np.arange(len(reps)), L)
    np.add.at(scores, (rows, label_idx[nearest].ravel()), weights.ravel())
    return classes[scores.argmax(axis=1)]


def magnet_error(reps, labels, centroids, centroid_labels, variance, L=128):
    """Classification error (fraction) of ``magnet_predict``."""
    preds = magnet_predict(reps, centroids, centroid_labels, variance, L)
    return float(np.mean(preds != np.asarray(labels)))
