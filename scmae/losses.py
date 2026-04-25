"""Loss functions for scMAE: NB reconstruction, InfoNCE contrastive, pseudo-labels."""

import torch
import torch.nn.functional as F
import numpy as np


def nb_log_likelihood(x, mu, theta):
    """
    Log probability of Negative Binomial distribution.

    Parameters
    ----------
    x : torch.Tensor
        Observed counts (non-negative).
    mu : torch.Tensor
        Mean parameter (positive).
    theta : torch.Tensor
        Inverse dispersion parameter (positive). Higher = lower variance.

    Returns
    -------
    torch.Tensor
        Log-probability, same shape as input.
    """
    eps = 1e-8
    mu = torch.clamp(mu, min=eps)
    theta = torch.clamp(theta, min=eps)

    log_theta_mu = torch.log(theta + mu)

    return (
        torch.lgamma(x + theta)
        - torch.lgamma(theta)
        - torch.lgamma(x + 1)
        + theta * (torch.log(theta) - log_theta_mu)
        + x * (torch.log(mu + eps) - log_theta_mu)
    )


def nb_reconstruction_loss(x, mu, theta, mask, padding_mask=None):
    """
    Negative Binomial reconstruction loss on masked, non-padded positions.

    Parameters
    ----------
    x : torch.Tensor
        Target expression [b, l].
    mu : torch.Tensor
        Predicted NB mean [b, l].
    theta : torch.Tensor
        Predicted NB inverse dispersion [b, l].
    mask : torch.Tensor
        Boolean, True = masked (should reconstruct) [b, l].
    padding_mask : torch.Tensor, optional
        Boolean, True = padding (ignore) [b, l].

    Returns
    -------
    torch.Tensor
        Scalar loss (negative log-likelihood, averaged over valid positions).
    """
    valid = mask.clone()
    if padding_mask is not None:
        valid = valid & (~padding_mask)

    if not valid.any():
        return torch.tensor(0.0, device=x.device, requires_grad=True)

    ll = nb_log_likelihood(x[valid], mu[valid], theta[valid])
    return -ll.mean()


def infonce_contrastive_loss(emb_A, emb_B, de_labels, temperature=0.07):
    """
    InfoNCE contrastive loss for gene-level representations.

    Positive pairs: genes with the same DE status.
    - Non-DE (0) genes are positive with other non-DE genes.
    - DE-up (1) genes are positive with other DE-up genes.
    - DE-down (-1) genes are positive with other DE-down genes.

    For each gene, its group A and group B embeddings share the same label,
    so cross-group pairs of the same gene are natural positives.

    Parameters
    ----------
    emb_A : torch.Tensor
        CLS embeddings from group A [b, d].
    emb_B : torch.Tensor
        CLS embeddings from group B [b, d].
    de_labels : torch.Tensor
        Per-gene DE labels [b]: 0=non-DE, 1=DE-up, -1=DE-down.
    temperature : float
        Temperature scaling for similarity.

    Returns
    -------
    torch.Tensor
        Scalar InfoNCE loss.
    """
    b = emb_A.shape[0]
    device = emb_A.device

    # Concatenate and normalize: [2b, d]
    embeddings = torch.cat([emb_A, emb_B], dim=0)
    embeddings = F.normalize(embeddings, dim=-1)

    # Pairwise cosine similarity: [2b, 2b]
    sim = torch.mm(embeddings, embeddings.t()) / temperature

    # Labels for concatenated embeddings: [2b]
    labels = torch.cat([de_labels, de_labels], dim=0)

    # Positive mask: same DE status
    positive_mask = (labels.unsqueeze(0) == labels.unsqueeze(1))  # [2b, 2b]

    # Exclude self-similarity
    self_mask = torch.eye(2 * b, dtype=torch.bool, device=device)
    positive_mask = positive_mask & (~self_mask)

    # For numerical stability, subtract max
    sim_max = sim.max(dim=1, keepdim=True).values.detach()
    sim = sim - sim_max

    exp_sim = torch.exp(sim)
    exp_sim = exp_sim * (~self_mask).float()

    pos_sum = (exp_sim * positive_mask.float()).sum(dim=1)
    all_sum = exp_sim.sum(dim=1)

    loss = -torch.log(pos_sum / (all_sum + 1e-8) + 1e-8)

    # Only include genes with at least one positive pair
    has_positive = positive_mask.any(dim=1)
    if has_positive.any():
        return loss[has_positive].mean()
    return torch.tensor(0.0, device=device, requires_grad=True)


def generate_pseudo_labels(X, group_labels):
    """
    Generate pseudo DE labels via Wilcoxon rank-sum test.

    Parameters
    ----------
    X : np.ndarray
        Expression matrix [n_cells, n_genes], raw counts.
    group_labels : np.ndarray
        Group assignments [n_cells], exactly 2 unique values.

    Returns
    -------
    np.ndarray
        Labels [n_genes]: 0=non-DE, 1=DE-up, -1=DE-down.
    """
    from scipy.stats import ranksums

    groups = np.unique(group_labels)
    if len(groups) != 2:
        raise ValueError(f"Expected 2 groups, got {len(groups)}")

    mask_A = (group_labels == groups[0])
    mask_B = (group_labels == groups[1])
    X_A = X[mask_A]
    X_B = X[mask_B]
    n_genes = X.shape[1]

    p_values = np.ones(n_genes)
    lfc = np.zeros(n_genes)
    pseudo = 1e-5

    for j in range(n_genes):
        a, b = X_A[:, j], X_B[:, j]
        lfc[j] = np.log2((b.mean() + pseudo) / (a.mean() + pseudo))
        if a.std() > 0 or b.std() > 0:
            _, p = ranksums(a, b)
            if not np.isnan(p):
                p_values[j] = p

    # Benjamini-Hochberg correction
    n = len(p_values)
    sorted_idx = np.argsort(p_values)
    p_adj = np.empty(n)
    cummin = 1.0
    for rank in range(n - 1, -1, -1):
        idx = sorted_idx[rank]
        val = p_values[idx] * n / (rank + 1)
        cummin = min(cummin, val)
        p_adj[idx] = min(cummin, 1.0)

    labels = np.zeros(n_genes, dtype=int)
    sig = (p_adj < 0.05) & (np.abs(lfc) > 0.5)
    labels[sig & (lfc > 0)] = 1
    labels[sig & (lfc < 0)] = -1

    return labels
