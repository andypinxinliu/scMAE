# tests/test_integration.py
"""End-to-end test: synthetic data -> train -> DE -> evaluate."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

try:
    import anndata
except ImportError:
    anndata = None

pytestmark = pytest.mark.skipif(anndata is None, reason="anndata not installed")


def test_end_to_end_with_ground_truth():
    """
    Full pipeline: create synthetic data with known DE genes,
    train scMAE, run DE inference, check that DE genes get higher scores.
    """
    from scmae import run_scmae_on_anndata, scmae_differential_expression

    np.random.seed(42)
    n_cells, n_genes = 100, 30
    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)

    # Genes 0-4: strongly up in group B (DE-up)
    X[50:, :5] = np.random.poisson(50, (50, 5))
    # Genes 5-9: strongly down in group B (DE-down)
    X[:50, 5:10] = np.random.poisson(50, (50, 5))
    # Genes 10-29: non-DE

    adata = anndata.AnnData(X)
    adata.obs['group'] = ['A'] * 50 + ['B'] * 50
    adata.var_names = [f'Gene_{i}' for i in range(n_genes)]

    de_labels = np.zeros(n_genes, dtype=int)
    de_labels[:5] = 1    # DE-up
    de_labels[5:10] = -1  # DE-down

    # Train
    model = run_scmae_on_anndata(
        adata, group_col='group', de_labels=de_labels,
        d_model=32, nhead=4, enc_layers=1, dec_layers=1,
        dim_feedforward=64, max_epochs=30, gene_batch_size=15,
        mask_ratio=0.5, verbose=False,
    )

    # Inference
    de = scmae_differential_expression(
        model, adata, group_col='group', group1='B', group2='A',
        n_samples=50, noise_std=0.1, delta=0.25,
        gene_batch_size=15, device='cpu', verbose=False,
    )

    # Check output format
    assert len(de) == n_genes
    assert 'lfc_mean' in de.columns
    assert 'bayes_factor' in de.columns
    assert 'proba_de' in de.columns

    # DE genes should have higher absolute LFC than non-DE genes on average
    de_genes_lfc = np.abs(de.loc[[f'Gene_{i}' for i in range(10)]]['lfc_mean']).mean()
    nonde_genes_lfc = np.abs(de.loc[[f'Gene_{i}' for i in range(10, 30)]]['lfc_mean']).mean()
    assert de_genes_lfc > nonde_genes_lfc, (
        f"DE genes should have higher |LFC|: {de_genes_lfc:.3f} vs {nonde_genes_lfc:.3f}"
    )

    print("PASS: test_end_to_end_with_ground_truth")
    print(f"  DE genes avg |LFC|: {de_genes_lfc:.3f}")
    print(f"  Non-DE genes avg |LFC|: {nonde_genes_lfc:.3f}")


def test_end_to_end_pseudo_labels():
    """Full pipeline with auto-generated pseudo-labels (no ground truth)."""
    from scmae import run_scmae_on_anndata, scmae_differential_expression

    np.random.seed(123)
    n_cells, n_genes = 80, 20
    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)
    X[40:, :5] = np.random.poisson(50, (40, 5))

    adata = anndata.AnnData(X)
    adata.obs['group'] = ['A'] * 40 + ['B'] * 40
    adata.var_names = [f'Gene_{i}' for i in range(n_genes)]

    # No de_labels -> pseudo-labels
    model = run_scmae_on_anndata(
        adata, group_col='group', de_labels=None,
        d_model=32, nhead=4, enc_layers=1, dec_layers=1,
        dim_feedforward=64, max_epochs=5, gene_batch_size=10,
        mask_ratio=0.5, verbose=False,
    )

    de = scmae_differential_expression(
        model, adata, group_col='group', group1='B', group2='A',
        n_samples=20, gene_batch_size=10, device='cpu', verbose=False,
    )

    assert len(de) == n_genes
    assert de['bayes_factor'].dtype == np.float64
    print("PASS: test_end_to_end_pseudo_labels")


def test_output_compatible_with_evaluation():
    """DE output exposes the standard summary columns downstream code expects."""
    from scmae import run_scmae_on_anndata, scmae_differential_expression

    np.random.seed(0)
    n_cells, n_genes = 60, 15
    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)
    X[30:, :3] = np.random.poisson(50, (30, 3))

    adata = anndata.AnnData(X)
    adata.obs['group'] = ['A'] * 30 + ['B'] * 30
    adata.var_names = [f'Gene_{i}' for i in range(n_genes)]

    de_labels = np.zeros(n_genes, dtype=int)
    de_labels[:3] = 1

    model = run_scmae_on_anndata(
        adata, group_col='group', de_labels=de_labels,
        d_model=32, nhead=4, enc_layers=1, dec_layers=1,
        dim_feedforward=64, max_epochs=3, gene_batch_size=15,
        mask_ratio=0.5, verbose=False,
    )

    de = scmae_differential_expression(
        model, adata, group_col='group', group1='B', group2='A',
        n_samples=10, gene_batch_size=15, device='cpu', verbose=False,
    )

    # The evaluation code expects these columns to exist
    assert 'lfc_mean' in de.columns
    assert 'bayes_factor' in de.columns
    assert 'proba_de' in de.columns
    assert 'is_de_fdr_0.05' in de.columns
    assert 'raw_mean1' in de.columns
    assert 'raw_mean2' in de.columns

    # Gene index should be string gene names
    assert all(isinstance(g, str) for g in de.index)
    print("PASS: test_output_compatible_with_evaluation")


if __name__ == '__main__':
    test_end_to_end_with_ground_truth()
    test_end_to_end_pseudo_labels()
    test_output_compatible_with_evaluation()
    print("\nAll integration tests passed!")
