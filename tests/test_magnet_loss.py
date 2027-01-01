"""Checks of the magnet loss and the cluster batch builder.

Run with:  python -m pytest tests
"""
import numpy as np
import torch

from magnet_loss.magnet_loss import MagnetLoss
from magnet_loss.magnet_tools import ClusterBatchBuilder, magnet_predict


def reference_magnet_loss(r, classes, m, d, alpha):
    """Direct float64 transcription of eq. (5) of Rippel et al. (2016)."""
    r = np.asarray(r, dtype=np.float64)
    n = m * d
    means = r.reshape(m, d, -1).mean(axis=1)
    cluster_classes = classes[::d]
    own = np.repeat(np.arange(m), d)
    var = sum(np.sum((r[i] - means[own[i]]) ** 2) for i in range(n)) / (m * d - 1)
    losses = []
    for i in range(n):
        num = np.exp(-np.sum((r[i] - means[own[i]]) ** 2) / (2 * var) - alpha)
        den = sum(np.exp(-np.sum((r[i] - means[j]) ** 2) / (2 * var))
                  for j in range(m) if cluster_classes[j] != classes[i])
        losses.append(max(0.0, -np.log(num / den)))
    return np.mean(losses), np.array(losses), var


def test_loss_matches_paper_formula():
    rng = np.random.default_rng(0)
    m, d, alpha = 6, 4, 1.0
    # two clusters share class 0, to check the "other class" mask uses classes, not clusters
    cluster_classes = np.array([0, 0, 1, 2, 3, 1])
    classes = np.repeat(cluster_classes, d)
    r = rng.normal(size=(m * d, 3)) + np.repeat(rng.normal(size=(m, 3)) * 2, d, axis=0)

    total, losses, var = MagnetLoss()(torch.tensor(r, dtype=torch.float64), classes, m, d, alpha)
    ref_total, ref_losses, ref_var = reference_magnet_loss(r, classes, m, d, alpha)

    np.testing.assert_allclose(var.item(), ref_var, rtol=1e-10)
    np.testing.assert_allclose(losses.numpy(), ref_losses, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(total.item(), ref_total, rtol=1e-8)


def test_loss_is_scale_invariant_and_finite():
    rng = np.random.default_rng(1)
    m, d = 4, 5
    classes = np.repeat(np.arange(m), d)
    r = torch.tensor(rng.normal(size=(m * d, 2)) + np.repeat(np.arange(m)[:, None] * 3.0, d, axis=0))
    a, _, _ = MagnetLoss()(r, classes, m, d)
    b, _, _ = MagnetLoss()(r * 1e-3, classes, m, d)
    np.testing.assert_allclose(a.item(), b.item(), rtol=1e-6)
    far, _, _ = MagnetLoss()(r * 1e3 + torch.repeat_interleave(torch.arange(m), d)[:, None] * 1e6,
                             classes, m, d)
    assert torch.isfinite(far)


def make_builder(k=4, m=4, d=3, per_class=200, num_classes=5, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(num_classes), per_class)
    reps = rng.normal(size=(len(labels), 2)) + labels[:, None] * 0.5
    builder = ClusterBatchBuilder(labels, k, m, d, seed=seed)
    builder.update_clusters(reps)
    return builder, labels


def test_gen_batch_layout_and_impostors():
    builder, labels = make_builder()
    for _ in range(50):
        inds, batch_classes = builder.gen_batch()
        assert len(inds) == builder.m * builder.d
        clusters = builder.assignments[inds].reshape(builder.m, builder.d)
        # every row of d examples comes from one cluster, and clusters are distinct
        assert (clusters == clusters[:, :1]).all()
        assert len(set(clusters[:, 0])) == builder.m
        seed, impostors = clusters[0, 0], clusters[1:, 0]
        # impostors are of another class than the seed and are its nearest such clusters
        assert (builder.get_class_ind(impostors) != builder.get_class_ind(seed)).all()
        dists = ((builder.centroids - builder.centroids[seed]) ** 2).sum(1)
        other = builder.cluster_classes != builder.get_class_ind(seed)
        assert dists[impostors].max() <= np.sort(dists[other])[builder.m - 2] + 1e-12
        # batch class ids agree with the true labels
        true = labels[inds]
        for a in np.unique(batch_classes):
            assert len(np.unique(true[batch_classes == a])) == 1
        assert len(np.unique(batch_classes)) == len(np.unique(true))


def test_class_index_is_integer():
    builder, _ = make_builder(k=8)
    assert builder.get_class_ind(13) == 1
    assert builder.get_class_ind(np.array([7, 8, 39])).tolist() == [0, 1, 4]


def test_zero_losses_count_as_measured_and_refresh_recomputes():
    builder, _ = make_builder()
    inds, _ = builder.gen_batch()
    builder.update_losses(inds, torch.zeros(len(inds)))
    assert builder.has_loss[inds].all()
    touched = np.unique(builder.assignments[inds])
    assert (builder.cluster_losses[touched] == 0).all()
    # a refresh with new assignments recomputes cluster losses from example losses
    rng = np.random.default_rng(3)
    builder.example_losses[:] = 0
    builder.has_loss[:] = True
    builder.example_losses[builder.labels == 2] = 1.0
    builder.update_clusters(rng.normal(size=(len(builder.labels), 2)))
    p = builder.seed_probabilities()
    assert np.isclose(p[builder.cluster_classes == 2].sum(), 1.0)


def test_magnet_predict_soft_nearest_cluster():
    centroids = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]])
    labels = np.array([3, 5, 5])
    reps = np.array([[0.1, 0.0], [0.9, 0.0], [9.0, 0.0]])
    assert magnet_predict(reps, centroids, labels, variance=0.1, L=3).tolist() == [3, 5, 5]
    # with L = 1 this is nearest-centroid classification
    assert magnet_predict(reps, centroids, labels, variance=1.0, L=1).tolist() == [3, 5, 5]
