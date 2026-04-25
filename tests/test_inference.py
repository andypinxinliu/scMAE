# tests/test_inference.py
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import torch

try:
    import anndata
except ImportError:
    anndata = None

pytestmark = pytest.mark.skipif(anndata is None, reason="anndata not installed")


def _make_trained_model_and_adata():
    """Helper: train a small model on synthetic data."""
    from scmae.training import run_scmae_on_anndata

    np.random.seed(42)
    n_cells, n_genes = 60, 20
    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)
    # Make genes 0-4 DE (high in B)
    X[30:, :5] = np.random.poisson(50, (30, 5))

    adata = anndata.AnnData(X)
    adata.obs['group'] = ['A'] * 30 + ['B'] * 30
    adata.var_names = [f'Gene_{i}' for i in range(n_genes)]

    de_labels = np.zeros(n_genes, dtype=int)
    de_labels[:5] = 1

    model = run_scmae_on_anndata(
        adata, group_col='group', de_labels=de_labels,
        d_model=32, nhead=4, enc_layers=1, dec_layers=1,
        dim_feedforward=64, max_epochs=5, gene_batch_size=10,
        mask_ratio=0.5, verbose=False,
    )
    return model, adata


def test_de_returns_dataframe():
    """DE analysis should return a DataFrame with expected columns."""
    from scmae.inference import scmae_differential_expression

    model, adata = _make_trained_model_and_adata()
    de = scmae_differential_expression(
        model, adata, group_col='group', group1='B', group2='A',
        n_samples=10, gene_batch_size=10, device='cpu', verbose=False,
    )

    import pandas as pd
    assert isinstance(de, pd.DataFrame), f"Expected DataFrame, got {type(de)}"
    expected_cols = ['lfc_mean', 'lfc_std', 'lfc_median', 'proba_de', 'bayes_factor',
                     'is_de_fdr_0.05', 'raw_mean1', 'raw_mean2']
    for col in expected_cols:
        assert col in de.columns, f"Missing column: {col}"
    assert len(de) == 20, f"Expected 20 genes, got {len(de)}"
    print("PASS: test_de_returns_dataframe")


def test_de_bayes_factor_range():
    """Bayes factors are signed log-odds; check finiteness and proba_de bounds."""
    from scmae.inference import scmae_differential_expression

    model, adata = _make_trained_model_and_adata()
    de = scmae_differential_expression(
        model, adata, group_col='group', group1='B', group2='A',
        n_samples=10, gene_batch_size=10, device='cpu', verbose=False,
    )
    assert np.isfinite(de['bayes_factor']).all(), "BF should be finite"
    assert (de['proba_de'] >= 0).all() and (de['proba_de'] <= 1).all(), "P(DE) in [0,1]"
    print("PASS: test_de_bayes_factor_range")


def test_de_gene_index():
    """DE results should be indexed by gene name."""
    from scmae.inference import scmae_differential_expression

    model, adata = _make_trained_model_and_adata()
    de = scmae_differential_expression(
        model, adata, group_col='group', group1='B', group2='A',
        n_samples=10, gene_batch_size=10, device='cpu', verbose=False,
    )
    assert de.index.name == 'gene' or list(de.index) == [f'Gene_{i}' for i in range(20)]
    print("PASS: test_de_gene_index")


def test_de_vanilla_mode():
    """Vanilla mode emits signed log-BF and the scVI-style summary columns."""
    from scmae.inference import scmae_differential_expression

    model, adata = _make_trained_model_and_adata()
    de = scmae_differential_expression(
        model, adata, group_col='group', group1='B', group2='A',
        n_samples=20, gene_batch_size=10, device='cpu', verbose=False,
        mode='vanilla',
    )
    for col in ['lfc_min', 'lfc_max', 'raw_normalized_mean1', 'raw_normalized_mean2',
                'non_zeros_proportion1', 'non_zeros_proportion2',
                'lfc_hdi_low_94', 'lfc_hdi_high_94', 'proba_not_de']:
        assert col in de.columns, f"Missing column: {col}"
    assert (de['lfc_max'] >= de['lfc_min']).all()
    assert (de['proba_de'] >= 0.5).all(), "vanilla proba_de = max(p_up, p_down) >= 0.5"
    assert np.isclose((de['proba_de'] + de['proba_not_de']).values, 1.0).all()
    print("PASS: test_de_vanilla_mode")


if __name__ == '__main__':
    test_de_returns_dataframe()
    test_de_bayes_factor_range()
    test_de_gene_index()
    test_de_vanilla_mode()
    print("\nAll inference tests passed!")
