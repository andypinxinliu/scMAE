# tests/test_training.py
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import torch

try:
    import anndata
    HAS_ANNDATA = True
except ImportError:
    HAS_ANNDATA = False


def test_train_one_epoch_runs():
    """One epoch should run without error and return loss dict."""
    from scmae.model import scMAE
    from scmae.dataset import GeneExpressionDataset
    from scmae.training import train_one_epoch
    from torch.utils.data import DataLoader

    np.random.seed(0)
    n_cells, n_genes = 60, 20
    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)
    group_labels = np.array(['A'] * 30 + ['B'] * 30)
    de_labels = np.zeros(n_genes, dtype=int)
    de_labels[:5] = 1

    ds = GeneExpressionDataset(X, group_labels, gene_batch_size=10,
                                de_labels=de_labels)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    model = scMAE(d_model=32, nhead=4, enc_layers=1, dec_layers=1,
                  dim_feedforward=64, mask_ratio=0.5, d_contrastive=16,
                  max_seq_len=40)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    losses = train_one_epoch(model, dl, optimizer, device='cpu')
    assert 'reconstruction_loss' in losses
    assert 'contrastive_loss' in losses
    assert 'total_loss' in losses
    assert losses['total_loss'] > 0
    print("PASS: test_train_one_epoch_runs")


def test_train_one_epoch_loss_decreases():
    """Loss should decrease over a few epochs."""
    from scmae.model import scMAE
    from scmae.dataset import GeneExpressionDataset
    from scmae.training import train_one_epoch
    from torch.utils.data import DataLoader

    np.random.seed(42)
    n_cells, n_genes = 40, 10
    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)
    group_labels = np.array(['A'] * 20 + ['B'] * 20)
    de_labels = np.zeros(n_genes, dtype=int)
    de_labels[:3] = 1

    ds = GeneExpressionDataset(X, group_labels, gene_batch_size=10,
                                de_labels=de_labels)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    model = scMAE(d_model=32, nhead=4, enc_layers=1, dec_layers=1,
                  dim_feedforward=64, mask_ratio=0.5, d_contrastive=16,
                  max_seq_len=25)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    first_loss = train_one_epoch(model, dl, optimizer, device='cpu')['total_loss']
    for _ in range(9):
        train_one_epoch(model, dl, optimizer, device='cpu')
    last_loss = train_one_epoch(model, dl, optimizer, device='cpu')['total_loss']

    assert last_loss < first_loss, f"Loss should decrease: {first_loss} -> {last_loss}"
    print("PASS: test_train_one_epoch_loss_decreases")


@pytest.mark.skipif(not HAS_ANNDATA, reason="anndata not installed")
def test_run_scmae_on_anndata():
    """run_scmae_on_anndata should return a trained model."""
    from scmae.training import run_scmae_on_anndata

    np.random.seed(0)
    n_cells, n_genes = 60, 20
    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)
    adata = anndata.AnnData(X)
    adata.obs['group'] = ['A'] * 30 + ['B'] * 30
    adata.var_names = [f'Gene_{i}' for i in range(n_genes)]

    de_labels = np.zeros(n_genes, dtype=int)
    de_labels[:5] = 1

    model = run_scmae_on_anndata(
        adata, group_col='group', de_labels=de_labels,
        d_model=32, nhead=4, enc_layers=1, dec_layers=1,
        dim_feedforward=64, max_epochs=3, gene_batch_size=10,
        mask_ratio=0.5, verbose=False,
    )
    assert model is not None
    assert hasattr(model, 'encoder')
    assert hasattr(model, 'decoder')
    print("PASS: test_run_scmae_on_anndata")


@pytest.mark.skipif(not HAS_ANNDATA, reason="anndata not installed")
def test_run_scmae_pseudo_labels():
    """When de_labels=None, pseudo-labels should be generated."""
    from scmae.training import run_scmae_on_anndata

    np.random.seed(0)
    n_cells, n_genes = 60, 20
    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)
    # Make genes 0-4 strongly DE
    X[30:, :5] = np.random.poisson(50, (30, 5))

    adata = anndata.AnnData(X)
    adata.obs['group'] = ['A'] * 30 + ['B'] * 30
    adata.var_names = [f'Gene_{i}' for i in range(n_genes)]

    model = run_scmae_on_anndata(
        adata, group_col='group', de_labels=None,  # triggers pseudo-labels
        d_model=32, nhead=4, enc_layers=1, dec_layers=1,
        dim_feedforward=64, max_epochs=2, gene_batch_size=10,
        mask_ratio=0.5, verbose=False,
    )
    assert model is not None
    print("PASS: test_run_scmae_pseudo_labels")


if __name__ == '__main__':
    test_train_one_epoch_runs()
    test_train_one_epoch_loss_decreases()
    test_run_scmae_on_anndata()
    test_run_scmae_pseudo_labels()
    print("\nAll training tests passed!")
