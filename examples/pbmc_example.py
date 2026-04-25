#!/usr/bin/env python3
"""
Public data example: scMAE on the PBMC 3k dataset.

Downloads the 10x Genomics PBMC 3k dataset via scanpy, clusters cells
into two groups, trains scMAE, and runs differential expression analysis.

The PBMC 3k dataset (~2,700 peripheral blood mononuclear cells) is the
most widely used benchmark dataset in single-cell genomics. It is freely
available from 10x Genomics.

Usage:
    python examples/pbmc_example.py
    python examples/pbmc_example.py --cluster-resolution 0.5 --max-epochs 30
"""

import argparse
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad

from scmae import run_scmae_on_anndata, scmae_differential_expression, save_scmae


def load_and_prepare_pbmc(
    min_genes=200,
    min_cells=3,
    n_top_genes=2000,
    cluster_resolution=0.5,
    seed=42,
):
    """
    Load PBMC 3k, preprocess, cluster, and create a two-group AnnData.

    The raw counts are preserved in adata.X for scMAE's Negative Binomial
    loss. Clustering is done on the normalized data to assign cell types,
    then the two largest clusters are selected for DE comparison.

    Returns
    -------
    adata : anndata.AnnData
        Subset of PBMC 3k with obs['group'] = '0' or '1' (cluster labels).
        X contains raw integer counts.
    cluster_names : tuple of str
        (cluster_0_name, cluster_1_name) for interpretability.
    """
    print("  Downloading PBMC 3k dataset...")
    adata = sc.datasets.pbmc3k()

    # Basic QC filtering
    sc.pp.filter_cells(adata, min_genes=min_genes)
    sc.pp.filter_genes(adata, min_cells=min_cells)
    print(f"  After QC: {adata.n_obs} cells, {adata.n_vars} genes")

    # Save raw counts before normalization
    adata.layers["counts"] = adata.X.copy()

    # Normalize + log for clustering only
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes)
    adata_hvg = adata[:, adata.var["highly_variable"]].copy()

    # PCA + neighbors + Leiden clustering
    sc.tl.pca(adata_hvg, svd_solver="arpack")
    sc.pp.neighbors(adata_hvg, n_pcs=20, random_state=seed)
    sc.tl.leiden(adata_hvg, resolution=cluster_resolution, random_state=seed)

    # Transfer cluster labels back
    adata.obs["leiden"] = adata_hvg.obs["leiden"]
    cluster_sizes = adata.obs["leiden"].value_counts()
    print(f"  Clusters found: {len(cluster_sizes)}")
    print(f"  Cluster sizes:\n{cluster_sizes.to_string()}")

    # Pick two largest clusters for DE comparison
    top2 = cluster_sizes.index[:2].tolist()
    mask = adata.obs["leiden"].isin(top2)
    adata_sub = adata[mask].copy()

    # Restore raw counts as X, subset to HVGs for tractable training
    adata_sub.X = adata_sub.layers["counts"]
    adata_sub = adata_sub[:, adata.var["highly_variable"]].copy()

    # Assign group labels
    adata_sub.obs["group"] = adata_sub.obs["leiden"].astype(str)

    group_counts = adata_sub.obs["group"].value_counts()
    print(f"\n  Selected clusters {top2[0]} vs {top2[1]}:")
    print(f"    Cluster {top2[0]}: {group_counts[top2[0]]} cells")
    print(f"    Cluster {top2[1]}: {group_counts[top2[1]]} cells")
    print(f"    Genes (HVG): {adata_sub.n_vars}")

    return adata_sub, tuple(top2)


def main():
    parser = argparse.ArgumentParser(description="scMAE PBMC 3k example")
    parser.add_argument("--cluster-resolution", type=float, default=0.5,
                        help="Leiden clustering resolution (higher = more clusters)")
    parser.add_argument("--n-top-genes", type=int, default=2000,
                        help="Number of highly variable genes to keep")
    parser.add_argument("--max-epochs", type=int, default=30,
                        help="Training epochs")
    parser.add_argument("--n-samples", type=int, default=500,
                        help="Posterior samples for DE inference")
    parser.add_argument("--delta", type=float, default=0.25,
                        help="LFC threshold for DE classification")
    parser.add_argument("--save-model", type=str, default=None,
                        help="Path to save trained model checkpoint (.pt)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # ── Step 1: Load and prepare data ─────────────────────────────────
    print("=" * 60)
    print("Step 1: Loading PBMC 3k dataset")
    print("=" * 60)

    adata, (group1, group2) = load_and_prepare_pbmc(
        n_top_genes=args.n_top_genes,
        cluster_resolution=args.cluster_resolution,
        seed=args.seed,
    )

    # ── Step 2: Train scMAE ───────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("Step 2: Training scMAE")
    print("=" * 60)

    model = run_scmae_on_anndata(
        adata,
        group_col="group",
        de_labels=None,  # pseudo-labels from Wilcoxon test
        # Architecture
        d_model=64, nhead=4, enc_layers=2, dec_layers=1,
        dim_feedforward=128,
        # Training
        max_epochs=args.max_epochs,
        gene_batch_size=32,
        learning_rate=1e-3,
        contrastive_weight=0.1,
        max_cells_per_group=500,
        early_stopping_patience=10,
        verbose=True,
    )

    # Optionally save checkpoint
    if args.save_model:
        save_scmae(model, args.save_model, extra_config={
            "dataset": "pbmc3k",
            "groups": [group1, group2],
            "n_cells": adata.n_obs,
            "n_genes": adata.n_vars,
        })
        print(f"  Model saved to: {args.save_model}")

    # ── Step 3: Differential expression ───────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"Step 3: DE analysis (cluster {group2} vs {group1})")
    print("=" * 60)

    de_results = scmae_differential_expression(
        model, adata,
        group_col="group",
        group1=group1, group2=group2,
        n_samples=args.n_samples,
        delta=args.delta,
        max_cells_per_group=500,
        verbose=True,
    )

    # ── Step 4: Inspect results ───────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("Step 4: Top DE genes")
    print("=" * 60)

    # Significant genes (Bayes Factor > 3)
    sig = de_results[de_results["bayes_factor"] > 3.0].copy()
    sig_up = sig[sig["lfc_mean"] > 0].sort_values("bayes_factor", ascending=False)
    sig_down = sig[sig["lfc_mean"] < 0].sort_values("bayes_factor", ascending=False)

    print(f"\n  Significant genes (BF > 3): {len(sig)}")
    print(f"    Upregulated in cluster {group2}: {len(sig_up)}")
    print(f"    Downregulated in cluster {group2}: {len(sig_down)}")

    print(f"\n  Top 10 upregulated genes (cluster {group2} vs {group1}):")
    if len(sig_up) > 0:
        print(sig_up[["lfc_mean", "bayes_factor", "proba_de"]].head(10).to_string())

    print(f"\n  Top 10 downregulated genes (cluster {group2} vs {group1}):")
    if len(sig_down) > 0:
        print(sig_down[["lfc_mean", "bayes_factor", "proba_de"]].head(10).to_string())

    # Save full results
    output_path = "pbmc3k_de_results.csv"
    de_results["gene"] = de_results.index
    de_results.to_csv(output_path, index=False)
    print(f"\n  Full results saved to: {output_path}")

    print(f"\n{'=' * 60}")
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
