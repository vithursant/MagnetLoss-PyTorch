import torch
import torch.nn as nn
import torch.nn.functional as F


class MagnetLoss(nn.Module):
    """Magnet loss from "Metric Learning with Adaptive Density Discrimination"
    by Oren Rippel, Manohar Paluri, Piotr Dollar and Lubomir Bourdev (ICLR 2016),
    https://arxiv.org/abs/1511.05939.

    The batch must hold ``m`` clusters of ``d`` consecutive examples each, as
    produced by ``ClusterBatchBuilder.gen_batch``. For an example r_n in
    cluster C(r_n) with class c(r_n):

        mu_c      = mean of the d examples of cluster c in the batch
        sigma^2   = 1 / (m d - 1) * sum_n ||r_n - mu_{C(r_n)}||^2
        L_n       = { -log( exp(-||r_n - mu_{C(r_n)}||^2 / (2 sigma^2) - alpha)
                            / sum_{c : class(c) != c(r_n)} exp(-||r_n - mu_c||^2 / (2 sigma^2)) ) }_+
        L         = mean_n L_n

    The log-ratio is evaluated with ``logsumexp`` so it stays finite when the
    clusters are well separated.

    Args:
        alpha: default cluster separation gap, used when ``forward`` is not
            given one.
    """

    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, r, classes, m, d, alpha=None):
        """
        Args:
            r: (m * d, emb_dim) batch of embeddings.
            classes: (m * d,) class label of each example (array or tensor).
            m: number of clusters in the batch.
            d: number of examples per cluster.
            alpha: cluster separation gap; defaults to ``self.alpha``.

        Returns:
            total_loss: scalar mean loss over the batch.
            losses: (m * d,) per-example losses, used to update the cluster index.
            variance: scalar sigma^2 estimate of the batch (detached).
        """
        alpha = self.alpha if alpha is None else alpha
        n = m * d
        if r.size(0) != n:
            raise ValueError(f"expected a batch of m * d = {n} examples, got {r.size(0)}")
        if m < 2:
            raise ValueError("the magnet loss needs at least two clusters per batch")

        classes = torch.as_tensor(classes, device=r.device).long().view(-1)

        # Cluster means within the batch: cluster j owns rows [j*d, (j+1)*d)
        cluster_means = r.view(m, d, -1).mean(dim=1)                  # (m, emb_dim)
        cluster_classes = classes[::d]                                # (m,)
        cluster_ids = torch.arange(m, device=r.device).repeat_interleave(d)

        # Squared distance of every example to every cluster mean
        sample_costs = (r.unsqueeze(1) - cluster_means.unsqueeze(0)).pow(2).sum(dim=2)  # (n, m)
        intra_cluster_costs = sample_costs[torch.arange(n, device=r.device), cluster_ids]

        # Unbiased variance estimate of the distance to the own cluster mean
        variance = intra_cluster_costs.sum() / (n - 1)
        var_normalizer = -1.0 / (2.0 * variance)

        # -log(numerator / denominator) = -log(numerator) + logsumexp(denominator terms)
        diff_class_mask = classes.unsqueeze(1) != cluster_classes.unsqueeze(0)          # (n, m)
        denom_logits = (var_normalizer * sample_costs).masked_fill(~diff_class_mask, float('-inf'))
        log_denominator = torch.logsumexp(denom_logits, dim=1)
        log_numerator = var_normalizer * intra_cluster_costs - alpha

        losses = F.relu(log_denominator - log_numerator)
        total_loss = losses.mean()

        return total_loss, losses, variance.detach()
