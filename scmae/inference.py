"""
Posterior sampling DE analysis for scMAE.

Mirrors scVI's `differential_expression` API:

- ``mode="change"`` (default): Bayes Factor on |change_fn(rate1, rate2)| > delta,
  matching scVI's "change" mode and the original scMAE paper.
- ``mode="vanilla"``: Bayes Factor on which group has the higher rate, matching
  scVI's "vanilla" mode (Lopez et al., Nat. Methods 2018).

Both modes share the same encode -> noise -> decode posterior sampling pass;
the modes differ only in how per-sample rates are summarised into Bayes
Factors and probabilities.
"""

import numpy as np
import scipy.sparse as sp
import pandas as pd
import torch


def _default_change_fn(rate1, rate2, eps):
    """Log2 fold change, in log-space for numerical stability."""
    return np.log2(rate2 + eps) - np.log2(rate1 + eps)


def _hdi(samples, mass=0.94):
    """Highest density interval over the last axis."""
    n = samples.shape[-1]
    sorted_samples = np.sort(samples, axis=-1)
    interval_idx_inc = int(np.floor(mass * n))
    n_intervals = n - interval_idx_inc
    interval_width = sorted_samples[..., interval_idx_inc:] - sorted_samples[..., :n_intervals]
    min_idx = np.argmin(interval_width, axis=-1)
    low = np.take_along_axis(sorted_samples, min_idx[..., None], axis=-1).squeeze(-1)
    high = np.take_along_axis(
        sorted_samples, (min_idx + interval_idx_inc)[..., None], axis=-1
    ).squeeze(-1)
    return low, high


def scmae_differential_expression(
    model, adata, group_col='group', group1='B', group2='A',
    n_samples=5000, noise_std=0.1, delta=0.25,
    mode='change', change_fn=None, pseudocounts=None,
    fdr_targets=(0.05, 0.1), cred_interval_lvls=(0.94,),
    gene_batch_size=64, samples_per_chunk=100,
    max_cells_per_group=500,
    device=None, use_amp=True, verbose=True,
):
    """
    Compute differential expression between two groups via posterior sampling.

    Parameters
    ----------
    model : scMAE
        Trained model.
    adata : anndata.AnnData
        Expression data (raw counts in .X).
    group_col : str
        Column in adata.obs for group labels.
    group1, group2 : str
        Group names. LFC = log2(group2 / group1). Positive LFC means higher in group2.
    n_samples : int
        Number of posterior samples.
    noise_std : float
        Std of Gaussian noise added to latent.
    delta : float
        LFC threshold for DE classification (used in ``mode="change"``).
    mode : {"change", "vanilla"}
        Bayes Factor formulation, mirroring scVI.

        - ``"change"``: BF = P(|change_fn| > delta) / P(|change_fn| <= delta)
        - ``"vanilla"``: BF = P(rate2 > rate1) / P(rate1 > rate2). ``delta`` and
          ``change_fn`` are ignored.
    change_fn : callable, optional
        Function ``f(rate1, rate2, eps) -> change`` of shape ``[n_samples, n_genes]``.
        Defaults to log2 fold change. Only used in ``mode="change"``.
    pseudocounts : float, optional
        Added to per-sample rates before applying ``change_fn`` to stabilise
        low-expressed genes. Default ``1e-6`` matches the prior behaviour.
    fdr_targets : tuple of float
        Significance levels at which to emit ``is_de_fdr_*`` columns
        (proba_de > 1 - alpha).
    cred_interval_lvls : tuple of float
        HDI mass levels to report for the LFC posterior (e.g. ``(0.94,)``
        emits ``lfc_hdi_low_94`` and ``lfc_hdi_high_94``). Pass an empty
        tuple to skip.
    gene_batch_size : int
        Genes processed per batch. Larger = faster but more VRAM.
    samples_per_chunk : int
        Posterior samples decoded at once. Larger = faster but more VRAM.
    max_cells_per_group : int, optional
        Subsample at most this many cells per group at inference time. The
        transformer decoder cross-attends over n_cells (O(n_cells^2)), so
        capping this is the biggest inference win. Set None to use all cells.
        Defaults to 500 — the same ceiling used during training, which keeps
        inference in-distribution.
    device : str, optional
    use_amp : bool
        When True and device is CUDA, run the encoder/decoder under fp16
        autocast for ~2x speedup. The LFC accumulation stays in fp32.
    verbose : bool

    Returns
    -------
    pd.DataFrame indexed by gene name with the following columns:

    Always emitted:
        ``proba_de``, ``proba_not_de``, ``bayes_factor``,
        ``lfc_mean``, ``lfc_median``, ``lfc_std``, ``lfc_min``, ``lfc_max``,
        ``raw_mean1``, ``raw_mean2``,
        ``raw_normalized_mean1``, ``raw_normalized_mean2``,
        ``non_zeros_proportion1``, ``non_zeros_proportion2``,
        ``delta``, ``mode``, ``pseudocounts``,
        plus one ``is_de_fdr_<a>`` column per entry of ``fdr_targets``,
        and a pair of ``lfc_hdi_low_<m>``/``lfc_hdi_high_<m>`` columns per
        entry of ``cred_interval_lvls``.
    """
    if mode not in ('change', 'vanilla'):
        raise ValueError(f"mode must be 'change' or 'vanilla', got {mode!r}")
    if change_fn is None:
        change_fn = _default_change_fn
    if pseudocounts is None:
        pseudocounts = 1e-6

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model.eval()
    model.to(device)

    X = adata.X
    if sp.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)
    _, n_genes = X.shape
    gene_names = list(adata.var_names)

    groups = adata.obs[group_col].astype(str).values
    mask1 = groups == str(group1)
    mask2 = groups == str(group2)

    X1_full = X[mask1]
    X2_full = X[mask2]

    # Raw and library-size-normalized per-cell stats are computed on the FULL
    # cell set so that reported summaries are not a function of the random
    # inference subsample.
    raw_mean1 = X1_full.mean(axis=0)
    raw_mean2 = X2_full.mean(axis=0)
    lib1_full = np.maximum(X1_full.sum(axis=1, keepdims=True), 1.0)
    lib2_full = np.maximum(X2_full.sum(axis=1, keepdims=True), 1.0)
    raw_normalized_mean1 = (X1_full / lib1_full).mean(axis=0)
    raw_normalized_mean2 = (X2_full / lib2_full).mean(axis=0)
    non_zeros_proportion1 = (X1_full > 0).mean(axis=0)
    non_zeros_proportion2 = (X2_full > 0).mean(axis=0)

    # Cap cells per group — decoder cost is O(n_cells^2). The posterior sample
    # variance comes from the injected latent noise, so a random cell subset
    # yields statistically equivalent LFC samples at a fraction of the cost.
    if max_cells_per_group is not None:
        if X1_full.shape[0] > max_cells_per_group:
            idx1 = np.random.choice(X1_full.shape[0], max_cells_per_group, replace=False)
            X1 = X1_full[idx1]
        else:
            X1 = X1_full
        if X2_full.shape[0] > max_cells_per_group:
            idx2 = np.random.choice(X2_full.shape[0], max_cells_per_group, replace=False)
            X2 = X2_full[idx2]
        else:
            X2 = X2_full
    else:
        X1 = X1_full
        X2 = X2_full

    n1, n2 = X1.shape[0], X2.shape[0]

    if verbose:
        print(
            f"DE [{mode}]: {group1} ({mask1.sum()} cells) vs {group2} ({mask2.sum()} cells) "
            f"| decoder on n1={n1}, n2={n2} cells (cap={max_cells_per_group})"
        )

    lib1 = np.maximum(X1.sum(axis=1), 1.0).astype(np.float32)
    lib2 = np.maximum(X2.sum(axis=1), 1.0).astype(np.float32)
    lib1_t = torch.from_numpy(lib1).to(device)
    lib2_t = torch.from_numpy(lib2).to(device)

    # Per-sample LFC and per-sample direction indicator (rate2 > rate1) drive
    # the change/vanilla Bayes Factors respectively.
    all_lfc_samples = np.zeros((n_genes, n_samples), dtype=np.float32)
    all_dir_samples = np.zeros((n_genes, n_samples), dtype=bool)

    amp_enabled = bool(use_amp and device == 'cuda')
    autocast_ctx = torch.amp.autocast('cuda', dtype=torch.float16, enabled=amp_enabled)

    with torch.no_grad(), autocast_ctx:
        for gene_start in range(0, n_genes, gene_batch_size):
            gene_end = min(gene_start + gene_batch_size, n_genes)
            n_gb = gene_end - gene_start

            e1 = torch.from_numpy(X1[:, gene_start:gene_end].T.copy()).to(device)
            e2 = torch.from_numpy(X2[:, gene_start:gene_end].T.copy()).to(device)

            _, seq1 = model.encode(e1)  # [n_gb, n1, d]
            _, seq2 = model.encode(e2)  # [n_gb, n2, d]

            d_model = seq1.shape[-1]

            sample_idx = 0
            while sample_idx < n_samples:
                chunk = min(samples_per_chunk, n_samples - sample_idx)

                noise1 = torch.randn(chunk, n_gb, n1, d_model, device=device) * noise_std
                noised1 = (seq1.unsqueeze(0) + noise1).reshape(chunk * n_gb, n1, d_model)

                noise2 = torch.randn(chunk, n_gb, n2, d_model, device=device) * noise_std
                noised2 = (seq2.unsqueeze(0) + noise2).reshape(chunk * n_gb, n2, d_model)

                mu1_flat, _ = model.decode(noised1, lib1_t)
                mu2_flat, _ = model.decode(noised2, lib2_t)

                rate1 = mu1_flat / lib1_t.unsqueeze(0)
                rate2 = mu2_flat / lib2_t.unsqueeze(0)

                mean_rate1 = rate1.mean(dim=1).reshape(chunk, n_gb).float().cpu().numpy()
                mean_rate2 = rate2.mean(dim=1).reshape(chunk, n_gb).float().cpu().numpy()

                lfc_chunk = change_fn(mean_rate1, mean_rate2, pseudocounts)
                all_lfc_samples[gene_start:gene_end, sample_idx:sample_idx + chunk] = lfc_chunk.T
                all_dir_samples[gene_start:gene_end, sample_idx:sample_idx + chunk] = (
                    mean_rate2 > mean_rate1
                ).T

                sample_idx += chunk
                del noise1, noise2, noised1, noised2, mu1_flat, mu2_flat, rate1, rate2

            del e1, e2, seq1, seq2
            if verbose and (gene_start // gene_batch_size) % 10 == 0:
                print(f"  Processed genes {gene_start}-{gene_end} / {n_genes}")

    lfc_mean = all_lfc_samples.mean(axis=1)
    lfc_std = all_lfc_samples.std(axis=1)
    lfc_median = np.median(all_lfc_samples, axis=1)
    lfc_min = all_lfc_samples.min(axis=1)
    lfc_max = all_lfc_samples.max(axis=1)

    if mode == 'change':
        n_de = (np.abs(all_lfc_samples) > delta).sum(axis=1)
        proba_de = n_de / n_samples
        bayes_factor = np.log(np.maximum(n_de, 1) / np.maximum(n_samples - n_de, 1))
    else:  # vanilla
        n_up = all_dir_samples.sum(axis=1)
        n_down = n_samples - n_up
        # Direction-agnostic DE probability: max of the two tails.
        proba_de = np.maximum(n_up, n_down) / n_samples
        # scVI vanilla BF is signed: positive when group2 > group1.
        bayes_factor = np.log(np.maximum(n_up, 1) / np.maximum(n_down, 1))

    proba_not_de = 1.0 - proba_de

    out = {
        'proba_de': proba_de,
        'proba_not_de': proba_not_de,
        'bayes_factor': bayes_factor.astype(np.float64),
        'lfc_mean': lfc_mean,
        'lfc_median': lfc_median,
        'lfc_std': lfc_std,
        'lfc_min': lfc_min,
        'lfc_max': lfc_max,
        'raw_mean1': raw_mean1,
        'raw_mean2': raw_mean2,
        'raw_normalized_mean1': raw_normalized_mean1,
        'raw_normalized_mean2': raw_normalized_mean2,
        'non_zeros_proportion1': non_zeros_proportion1,
        'non_zeros_proportion2': non_zeros_proportion2,
    }

    for alpha in fdr_targets:
        out[f'is_de_fdr_{alpha}'] = proba_de > (1.0 - alpha)

    for mass in cred_interval_lvls:
        low, high = _hdi(all_lfc_samples, mass=mass)
        tag = int(round(mass * 100))
        out[f'lfc_hdi_low_{tag}'] = low
        out[f'lfc_hdi_high_{tag}'] = high

    out['delta'] = np.full(n_genes, delta, dtype=np.float32)
    out['mode'] = np.array([mode] * n_genes)
    out['pseudocounts'] = np.full(n_genes, pseudocounts, dtype=np.float32)

    de_results = pd.DataFrame(out, index=pd.Index(gene_names, name='gene'))

    if verbose:
        n_up = ((lfc_mean > 0) & (proba_de > 0.5)).sum()
        n_down = ((lfc_mean < 0) & (proba_de > 0.5)).sum()
        print(f"  DE results: {n_up} up, {n_down} down out of {n_genes} genes")

    return de_results
