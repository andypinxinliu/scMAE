# scmae/calibration.py
"""Permutation-based calibration and multi-group DE for scMAE."""

import numpy as np
import pandas as pd

from .inference import scmae_differential_expression


def _bh_correct(p_values):
    """
    Benjamini-Hochberg multiple testing correction.

    Parameters
    ----------
    p_values : np.ndarray [n]

    Returns
    -------
    np.ndarray [n] adjusted p-values.
    """
    n = len(p_values)
    sorted_idx = np.argsort(p_values)
    p_adj = np.empty(n)
    cummin = 1.0
    for rank in range(n - 1, -1, -1):
        idx = sorted_idx[rank]
        val = p_values[idx] * n / (rank + 1)
        cummin = min(cummin, val)
        p_adj[idx] = min(cummin, 1.0)
    return p_adj


def permutation_calibrate(
    model, adata, de_results,
    group_col='group', group1='B', group2='A',
    n_permutations=100, n_samples_perm=500, delta=0.25,
    alpha=0.05, statistic='proba_de',
    gene_batch_size=32, device=None, verbose=True,
):
    """
    Permutation-based calibration of scMAE DE statistics.

    Shuffles group labels R times, runs DE each time, and computes
    empirical p-values from the pooled null distribution.

    Parameters
    ----------
    model : scMAE
        Trained model (not retrained during permutation).
    adata : anndata.AnnData
        Expression data (raw counts).
    de_results : pd.DataFrame
        DE results from scmae_differential_expression() with real labels.
    group_col : str
        Column in adata.obs for group labels.
    group1, group2 : str
        Same group names used to produce de_results.
    n_permutations : int
        Number of label permutations (R). Default 100.
    n_samples_perm : int
        Posterior samples per permutation DE run. Default 500.
    delta : float
        LFC threshold, passed to DE function.
    alpha : float
        Significance level for thresholding. Default 0.05.
    statistic : str
        Column to use as test statistic: 'proba_de', 'bayes_factor', or 'lfc_mean'.
        For 'lfc_mean', absolute value is used.
    gene_batch_size : int
    device : str, optional
    verbose : bool

    Returns
    -------
    pd.DataFrame
        Copy of de_results with added columns:
        perm_p_value, perm_p_value_adj, is_de_perm_{alpha}, perm_threshold.
    """
    if statistic not in ('proba_de', 'bayes_factor', 'lfc_mean'):
        raise ValueError(f"statistic must be 'proba_de', 'bayes_factor', or 'lfc_mean', got '{statistic}'")

    # Step 1: Extract real statistics
    s_real = de_results[statistic].values.copy()
    if statistic == 'lfc_mean':
        s_real = np.abs(s_real)
    n_genes = len(s_real)

    # Step 2: Permutation loop
    s_perm_all = np.zeros((n_permutations, n_genes), dtype=np.float32)

    for r in range(n_permutations):
        if verbose:
            print(f"  Permutation {r+1}/{n_permutations}")

        adata_perm = adata.copy()
        shuffled_labels = adata_perm.obs[group_col].values.copy()
        np.random.shuffle(shuffled_labels)
        adata_perm.obs[group_col] = shuffled_labels

        de_perm = scmae_differential_expression(
            model, adata_perm,
            group_col=group_col, group1=group1, group2=group2,
            n_samples=n_samples_perm, delta=delta,
            gene_batch_size=gene_batch_size, device=device, verbose=False,
        )

        s_perm = de_perm[statistic].values
        if statistic == 'lfc_mean':
            s_perm = np.abs(s_perm)
        s_perm_all[r, :] = s_perm

    # Step 3: Compute empirical p-values
    s_perm_flat = s_perm_all.ravel()
    rp = len(s_perm_flat)

    p_values = np.empty(n_genes)
    for j in range(n_genes):
        count = (s_perm_flat >= s_real[j]).sum()
        p_values[j] = (1 + count) / (1 + rp)

    # Step 4: BH correction
    p_adj = _bh_correct(p_values)

    # Step 5: Global threshold t_alpha
    s_perm_sorted = np.sort(s_perm_flat)[::-1]
    idx = min(int(np.floor(alpha * rp)), rp - 1)
    t_alpha = float(s_perm_sorted[idx]) if rp > 0 else 0.0

    # Build output
    result = de_results.copy()
    result['perm_p_value'] = p_values
    result['perm_p_value_adj'] = p_adj
    result[f'is_de_perm_{alpha}'] = p_adj < alpha
    result['perm_threshold'] = t_alpha

    if verbose:
        n_sig = (p_adj < alpha).sum()
        print(f"  Calibration complete: {n_sig} genes significant at alpha={alpha}")
        print(f"  Global threshold (t_alpha): {t_alpha:.4f}")

    return result


def scmae_multigroup_de(
    model, adata, group_col='group', reference_group=None,
    n_samples=5000, noise_std=0.1, delta=0.25,
    gene_batch_size=32, device=None, verbose=True,
):
    """
    Multi-group differential expression via pairwise comparisons.

    For each non-reference group g, calls scmae_differential_expression()
    to compute LFC, P(DE), and BF for g vs reference. Combines results
    with max-statistic across groups.

    Parameters
    ----------
    model : scMAE
        Trained model.
    adata : anndata.AnnData
        Expression data with >= 2 groups in group_col.
    group_col : str
        Column in adata.obs for group labels.
    reference_group : str, optional
        Baseline group. If None, uses first group alphabetically.
    n_samples : int
        Posterior samples per pairwise comparison.
    noise_std : float
        Noise std for posterior sampling.
    delta : float
        LFC threshold.
    gene_batch_size : int
    device : str, optional
    verbose : bool

    Returns
    -------
    pd.DataFrame
        Indexed by gene name with per-group columns (lfc_mean_{g}, lfc_std_{g},
        proba_de_{g}, bayes_factor_{g}) and combined columns (max_abs_lfc,
        max_proba_de, max_bayes_factor).
    """
    groups = sorted(adata.obs[group_col].astype(str).unique())
    if len(groups) < 2:
        raise ValueError(f"Need >= 2 groups, got {len(groups)}")

    if reference_group is None:
        reference_group = groups[0]
    elif str(reference_group) not in groups:
        raise ValueError(f"Reference group '{reference_group}' not in {groups}")
    reference_group = str(reference_group)

    compare_groups = [g for g in groups if g != reference_group]

    if verbose:
        print(f"Multi-group DE: {compare_groups} vs reference '{reference_group}'")

    pairwise_results = {}
    for g in compare_groups:
        if verbose:
            print(f"  Computing DE: {g} vs {reference_group}")
        de = scmae_differential_expression(
            model, adata, group_col=group_col, group1=g, group2=reference_group,
            n_samples=n_samples, noise_std=noise_std, delta=delta,
            gene_batch_size=gene_batch_size, device=device, verbose=False,
        )
        pairwise_results[g] = de

    gene_names = list(pairwise_results[compare_groups[0]].index)
    result = pd.DataFrame(index=pd.Index(gene_names, name='gene'))

    for g in compare_groups:
        de = pairwise_results[g]
        result[f'lfc_mean_{g}'] = de['lfc_mean'].values
        result[f'lfc_std_{g}'] = de['lfc_std'].values
        result[f'proba_de_{g}'] = de['proba_de'].values
        result[f'bayes_factor_{g}'] = de['bayes_factor'].values

    lfc_cols = [f'lfc_mean_{g}' for g in compare_groups]
    proba_cols = [f'proba_de_{g}' for g in compare_groups]
    bf_cols = [f'bayes_factor_{g}' for g in compare_groups]

    result['max_abs_lfc'] = result[lfc_cols].abs().max(axis=1)
    result['max_proba_de'] = result[proba_cols].max(axis=1)
    result['max_bayes_factor'] = result[bf_cols].max(axis=1)

    if verbose:
        print(f"  Multi-group DE complete: {len(gene_names)} genes, {len(compare_groups)} comparisons")

    return result
