import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np


def test_nb_log_likelihood_shape():
    """NB log-likelihood should return same shape as input."""
    from scmae.losses import nb_log_likelihood
    x = torch.tensor([0.0, 1.0, 5.0, 10.0])
    mu = torch.tensor([1.0, 2.0, 5.0, 8.0])
    theta = torch.tensor([1.0, 1.0, 1.0, 1.0])
    ll = nb_log_likelihood(x, mu, theta)
    assert ll.shape == x.shape, f"Expected shape {x.shape}, got {ll.shape}"
    print("PASS: test_nb_log_likelihood_shape")


def test_nb_log_likelihood_values():
    """NB log-likelihood should be non-positive (log probabilities)."""
    from scmae.losses import nb_log_likelihood
    x = torch.tensor([0.0, 1.0, 5.0, 10.0, 100.0])
    mu = torch.tensor([1.0, 2.0, 5.0, 8.0, 50.0])
    theta = torch.tensor([1.0, 1.0, 10.0, 10.0, 100.0])
    ll = nb_log_likelihood(x, mu, theta)
    assert (ll <= 0).all(), f"Log-likelihood should be <= 0, got {ll}"
    print("PASS: test_nb_log_likelihood_values")


def test_nb_log_likelihood_higher_at_mode():
    """NB should assign higher probability near the mean."""
    from scmae.losses import nb_log_likelihood
    mu = torch.tensor([10.0])
    theta = torch.tensor([100.0])  # high theta = low variance
    ll_at_mean = nb_log_likelihood(torch.tensor([10.0]), mu, theta)
    ll_far = nb_log_likelihood(torch.tensor([100.0]), mu, theta)
    assert ll_at_mean > ll_far, f"Expected higher ll at mean, got {ll_at_mean} vs {ll_far}"
    print("PASS: test_nb_log_likelihood_higher_at_mode")


def test_nb_reconstruction_loss():
    """Reconstruction loss should only use masked, non-padded positions."""
    from scmae.losses import nb_reconstruction_loss
    b, l = 4, 10
    x = torch.ones(b, l) * 5
    mu = torch.ones(b, l) * 5
    theta = torch.ones(b, l) * 10
    mask = torch.zeros(b, l, dtype=torch.bool)
    mask[:, :3] = True  # mask first 3 cells
    padding_mask = torch.zeros(b, l, dtype=torch.bool)
    padding_mask[:, 8:] = True  # last 2 are padding

    loss = nb_reconstruction_loss(x, mu, theta, mask, padding_mask)
    assert loss.ndim == 0, "Loss should be scalar"
    assert loss.item() >= 0, "NB NLL loss should be non-negative"
    print("PASS: test_nb_reconstruction_loss")


def test_nb_reconstruction_loss_no_valid():
    """Loss should be 0 when no valid masked positions."""
    from scmae.losses import nb_reconstruction_loss
    b, l = 4, 10
    x = torch.ones(b, l) * 5
    mu = torch.ones(b, l) * 5
    theta = torch.ones(b, l) * 10
    mask = torch.zeros(b, l, dtype=torch.bool)  # nothing masked
    loss = nb_reconstruction_loss(x, mu, theta, mask)
    assert loss.item() == 0.0, f"Expected 0 loss, got {loss.item()}"
    print("PASS: test_nb_reconstruction_loss_no_valid")


def test_infonce_shape_and_grad():
    """InfoNCE loss should be scalar with gradient."""
    from scmae.losses import infonce_contrastive_loss
    b = 8
    d = 64
    emb_A = torch.randn(b, d, requires_grad=True)
    emb_B = torch.randn(b, d, requires_grad=True)
    de_labels = torch.zeros(b, dtype=torch.long)  # all non-DE
    de_labels[0] = 1   # DE up
    de_labels[1] = -1  # DE down

    loss = infonce_contrastive_loss(emb_A, emb_B, de_labels, temperature=0.07)
    assert loss.ndim == 0, "Loss should be scalar"
    loss.backward()
    assert emb_A.grad is not None, "Should have gradients"
    print("PASS: test_infonce_shape_and_grad")


def test_infonce_similar_embeddings_lower_loss():
    """Non-DE genes with identical A/B embeddings should give lower loss than random."""
    from scmae.losses import infonce_contrastive_loss
    b = 16
    d = 64
    de_labels = torch.zeros(b, dtype=torch.long)  # all non-DE

    # Identical embeddings for A and B
    shared = torch.randn(b, d)
    loss_same = infonce_contrastive_loss(shared.clone(), shared.clone(), de_labels)

    # Random different embeddings
    loss_diff = infonce_contrastive_loss(torch.randn(b, d), torch.randn(b, d), de_labels)

    assert loss_same < loss_diff, f"Same embeddings should have lower loss: {loss_same} vs {loss_diff}"
    print("PASS: test_infonce_similar_embeddings_lower_loss")


def test_generate_pseudo_labels():
    """Pseudo-labels should detect obvious DE genes."""
    from scmae.losses import generate_pseudo_labels
    np.random.seed(42)
    n_cells = 200
    n_genes = 50

    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)
    group_labels = np.array(['A'] * 100 + ['B'] * 100)

    # Make first 5 genes strongly DE (10x higher in B)
    X[100:, :5] = np.random.poisson(50, (100, 5))

    labels = generate_pseudo_labels(X, group_labels)
    assert labels.shape == (n_genes,), f"Expected shape ({n_genes},), got {labels.shape}"
    assert set(np.unique(labels)).issubset({-1, 0, 1}), f"Labels should be -1, 0, or 1"
    # At least some of the first 5 genes should be detected as DE
    assert (labels[:5] != 0).sum() >= 3, f"Expected >=3 DE genes in first 5, got {(labels[:5] != 0).sum()}"
    print("PASS: test_generate_pseudo_labels")


if __name__ == '__main__':
    test_nb_log_likelihood_shape()
    test_nb_log_likelihood_values()
    test_nb_log_likelihood_higher_at_mode()
    test_nb_reconstruction_loss()
    test_nb_reconstruction_loss_no_valid()
    test_infonce_shape_and_grad()
    test_infonce_similar_embeddings_lower_loss()
    test_generate_pseudo_labels()
    print("\nAll loss tests passed!")
