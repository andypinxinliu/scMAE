# tests/test_calibration.py
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

try:
    import anndata
except ImportError:
    anndata = None

pytestmark = pytest.mark.skipif(anndata is None, reason="anndata not installed")


def _make_trained_model_and_adata():
    """Helper: train a small model on synthetic data with known DE genes."""
    from scmae.training import run_scmae_on_anndata

    np.random.seed(42)
    n_cells, n_genes = 80, 20
    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)
    X[40:, :5] = np.random.poisson(50, (40, 5))

    adata = anndata.AnnData(X)
    adata.obs['group'] = ['A'] * 40 + ['B'] * 40
    adata.var_names = [f'Gene_{i}' for i in range(n_genes)]

    de_labels = np.zeros(n_genes, dtype=int)
    de_labels[:5] = 1

    model = run_scmae_on_anndata(
        adata, group_col='group', de_labels=de_labels,
        d_model=32, nhead=4, enc_layers=1, dec_layers=1,
        dim_feedforward=64, max_epochs=10, gene_batch_size=10,
        mask_ratio=0.25, verbose=False,
    )
    return model, adata


def test_permutation_calibrate_returns_dataframe():
    from scmae.inference import scmae_differential_expression
    from scmae.calibration import permutation_calibrate

    model, adata = _make_trained_model_and_adata()
    de_results = scmae_differential_expression(
        model, adata, group_col='group', group1='B', group2='A',
        n_samples=20, gene_batch_size=10, device='cpu', verbose=False,
    )
    calibrated = permutation_calibrate(
        model, adata, de_results,
        group_col='group', group1='B', group2='A',
        n_permutations=3, n_samples_perm=10, alpha=0.05,
        statistic='proba_de', gene_batch_size=10, device='cpu', verbose=False,
    )

    import pandas as pd
    assert isinstance(calibrated, pd.DataFrame)
    assert len(calibrated) == 20
    assert 'lfc_mean' in calibrated.columns
    assert 'bayes_factor' in calibrated.columns
    assert 'perm_p_value' in calibrated.columns
    assert 'perm_p_value_adj' in calibrated.columns
    assert 'is_de_perm_0.05' in calibrated.columns
    assert 'perm_threshold' in calibrated.columns
    print("PASS: test_permutation_calibrate_returns_dataframe")


def test_permutation_calibrate_p_value_range():
    from scmae.inference import scmae_differential_expression
    from scmae.calibration import permutation_calibrate

    model, adata = _make_trained_model_and_adata()
    de_results = scmae_differential_expression(
        model, adata, group_col='group', group1='B', group2='A',
        n_samples=20, gene_batch_size=10, device='cpu', verbose=False,
    )
    calibrated = permutation_calibrate(
        model, adata, de_results,
        group_col='group', group1='B', group2='A',
        n_permutations=3, n_samples_perm=10, alpha=0.05,
        statistic='proba_de', gene_batch_size=10, device='cpu', verbose=False,
    )

    assert (calibrated['perm_p_value'] > 0).all(), "p-values must be > 0"
    assert (calibrated['perm_p_value'] <= 1).all(), "p-values must be <= 1"
    assert (calibrated['perm_p_value_adj'] > 0).all(), "adjusted p-values must be > 0"
    assert (calibrated['perm_p_value_adj'] <= 1).all(), "adjusted p-values must be <= 1"
    assert calibrated['is_de_perm_0.05'].dtype == bool
    print("PASS: test_permutation_calibrate_p_value_range")


def test_permutation_calibrate_threshold():
    from scmae.inference import scmae_differential_expression
    from scmae.calibration import permutation_calibrate

    model, adata = _make_trained_model_and_adata()
    de_results = scmae_differential_expression(
        model, adata, group_col='group', group1='B', group2='A',
        n_samples=20, gene_batch_size=10, device='cpu', verbose=False,
    )
    calibrated = permutation_calibrate(
        model, adata, de_results,
        group_col='group', group1='B', group2='A',
        n_permutations=3, n_samples_perm=10, alpha=0.05,
        statistic='proba_de', gene_batch_size=10, device='cpu', verbose=False,
    )

    thresholds = calibrated['perm_threshold'].unique()
    assert len(thresholds) == 1, f"Expected 1 unique threshold, got {len(thresholds)}"
    assert thresholds[0] >= 0, "Threshold should be non-negative"
    print("PASS: test_permutation_calibrate_threshold")


def test_permutation_calibrate_statistic_options():
    from scmae.inference import scmae_differential_expression
    from scmae.calibration import permutation_calibrate

    model, adata = _make_trained_model_and_adata()
    de_results = scmae_differential_expression(
        model, adata, group_col='group', group1='B', group2='A',
        n_samples=20, gene_batch_size=10, device='cpu', verbose=False,
    )

    for stat in ['proba_de', 'bayes_factor', 'lfc_mean']:
        calibrated = permutation_calibrate(
            model, adata, de_results,
            group_col='group', group1='B', group2='A',
            n_permutations=2, n_samples_perm=10, alpha=0.05,
            statistic=stat, gene_batch_size=10, device='cpu', verbose=False,
        )
        assert 'perm_p_value' in calibrated.columns, f"Failed for statistic={stat}"
    print("PASS: test_permutation_calibrate_statistic_options")


def test_multigroup_de_returns_dataframe():
    """Multi-group DE should return DataFrame with per-group and combined columns."""
    from scmae.training import run_scmae_on_anndata
    from scmae.calibration import scmae_multigroup_de

    np.random.seed(42)
    n_cells, n_genes = 90, 15
    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)
    X[60:, :5] = np.random.poisson(50, (30, 5))

    adata = anndata.AnnData(X)
    adata.obs['group'] = ['A'] * 30 + ['B'] * 30 + ['C'] * 30
    adata.var_names = [f'Gene_{i}' for i in range(n_genes)]

    adata_ab = adata[adata.obs['group'].isin(['A', 'B'])].copy()
    de_labels = np.zeros(n_genes, dtype=int)
    model = run_scmae_on_anndata(
        adata_ab, group_col='group', de_labels=de_labels,
        d_model=32, nhead=4, enc_layers=1, dec_layers=1,
        dim_feedforward=64, max_epochs=5, gene_batch_size=15,
        mask_ratio=0.25, verbose=False,
    )

    result = scmae_multigroup_de(
        model, adata, group_col='group', reference_group='A',
        n_samples=20, gene_batch_size=15, device='cpu', verbose=False,
    )

    import pandas as pd
    assert isinstance(result, pd.DataFrame)
    assert len(result) == n_genes
    assert 'lfc_mean_B' in result.columns
    assert 'lfc_mean_C' in result.columns
    assert 'proba_de_B' in result.columns
    assert 'proba_de_C' in result.columns
    assert 'bayes_factor_B' in result.columns
    assert 'bayes_factor_C' in result.columns
    assert 'max_abs_lfc' in result.columns
    assert 'max_proba_de' in result.columns
    assert 'max_bayes_factor' in result.columns
    print("PASS: test_multigroup_de_returns_dataframe")


def test_multigroup_de_default_reference():
    """When reference_group=None, should use first group alphabetically."""
    from scmae.training import run_scmae_on_anndata
    from scmae.calibration import scmae_multigroup_de

    np.random.seed(42)
    n_cells, n_genes = 60, 10
    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)

    adata = anndata.AnnData(X)
    adata.obs['group'] = ['B'] * 20 + ['A'] * 20 + ['C'] * 20
    adata.var_names = [f'Gene_{i}' for i in range(n_genes)]

    adata_ab = adata[adata.obs['group'].isin(['A', 'B'])].copy()
    de_labels = np.zeros(n_genes, dtype=int)
    model = run_scmae_on_anndata(
        adata_ab, group_col='group', de_labels=de_labels,
        d_model=32, nhead=4, enc_layers=1, dec_layers=1,
        dim_feedforward=64, max_epochs=3, gene_batch_size=10,
        mask_ratio=0.25, verbose=False,
    )

    result = scmae_multigroup_de(
        model, adata, group_col='group', reference_group=None,
        n_samples=10, gene_batch_size=10, device='cpu', verbose=False,
    )

    assert 'lfc_mean_B' in result.columns
    assert 'lfc_mean_C' in result.columns
    assert 'lfc_mean_A' not in result.columns
    print("PASS: test_multigroup_de_default_reference")


def test_multigroup_de_two_groups_works():
    """Multi-group DE should work with exactly 2 groups."""
    from scmae.calibration import scmae_multigroup_de

    model, adata = _make_trained_model_and_adata()

    result = scmae_multigroup_de(
        model, adata, group_col='group', reference_group='A',
        n_samples=10, gene_batch_size=10, device='cpu', verbose=False,
    )

    assert len(result) == 20
    assert 'lfc_mean_B' in result.columns
    assert 'max_abs_lfc' in result.columns
    print("PASS: test_multigroup_de_two_groups_works")


if __name__ == '__main__':
    test_permutation_calibrate_returns_dataframe()
    test_permutation_calibrate_p_value_range()
    test_permutation_calibrate_threshold()
    test_permutation_calibrate_statistic_options()
    test_multigroup_de_returns_dataframe()
    test_multigroup_de_default_reference()
    test_multigroup_de_two_groups_works()
    print("\nAll calibration tests passed!")
