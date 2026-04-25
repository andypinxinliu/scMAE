#!/usr/bin/env python3
"""
Synthetic data example for scMAE.

Generates a two-group gene expression matrix with known DE genes,
trains scMAE, runs differential expression analysis, and evaluates
how well the model recovers the ground truth.

No external data needed -- fully self-contained.

Usage:
    python examples/synthetic_example.py
    python examples/synthetic_example.py --n-cells 2000 --n-genes 500 --n-de 50
"""

import argparse
import numpy as np
import pandas as pd
import anndata as ad

from scmae import run_scmae_on_anndata, scmae_differential_expression


def simulate_two_group_counts(
    n_cells_per_group=1000,
    n_genes=500,
    n_de_up=25,
    n_de_down=25,
    base_mean=5.0,
    de_fold_change=3.0,
    dispersion=0.3,
    seed=42,
):
    """
    Simulate a two-group scRNA-seq count matrix with known DE genes.

    Uses a Negative Binomial distribution (standard for scRNA-seq).
    Group A is the baseline; Group B has fold-change differences for
    the first `n_de_up` genes (upregulated) and the next `n_de_down`
    genes (downregulated).

    Returns
    -------
    adata : anndata.AnnData
        Cells x genes count matrix with obs['group'] = 'A' or 'B'.
    de_labels : np.ndarray
        Per-gene label: 1 = up in B, -1 = down in B, 0 = non-DE.
    """
    rng = np.random.default_rng(seed)
    n_cells = 2 * n_cells_per_group
    n_de = n_de_up + n_de_down

    # Base expression rates per gene (log-normal to mimic real data)
    gene_means = rng.lognormal(mean=np.log(base_mean), sigma=1.0, size=n_genes)

    # Build mean matrix [n_cells, n_genes]
    mu = np.tile(gene_means, (n_cells, 1))

    # Apply fold changes for group B (second half of cells)
    # Up-regulated genes: higher in B
    mu[n_cells_per_group:, :n_de_up] *= de_fold_change
    # Down-regulated genes: lower in B
    mu[n_cells_per_group:, n_de_up:n_de] /= de_fold_change

    # Add per-cell library size variation
    lib_size_factors = rng.lognormal(mean=0, sigma=0.5, size=(n_cells, 1))
    mu = mu * lib_size_factors

    # Sample counts from Negative Binomial
    # NB parameterized as: mean=mu, var=mu + mu^2/theta
    theta = 1.0 / dispersion  # inverse dispersion
    prob = theta / (theta + mu)
    counts = rng.negative_binomial(n=theta, p=prob).astype(np.float32)

    # Build AnnData
    gene_names = [f"Gene_{i}" for i in range(n_genes)]
    cell_names = [f"Cell_{i}" for i in range(n_cells)]
    groups = np.array(["A"] * n_cells_per_group + ["B"] * n_cells_per_group)

    adata = ad.AnnData(
        X=counts,
        obs=pd.DataFrame({"group": groups}, index=cell_names),
        var=pd.DataFrame(index=gene_names),
    )

    # Ground truth DE labels
    de_labels = np.zeros(n_genes, dtype=int)
    de_labels[:n_de_up] = 1       # up in B
    de_labels[n_de_up:n_de] = -1  # down in B

    return adata, de_labels


def main():
    parser = argparse.ArgumentParser(description="scMAE synthetic data example")
    parser.add_argument("--n-cells", type=int, default=2000,
                        help="Total cells (split equally between groups)")
    parser.add_argument("--n-genes", type=int, default=500,
                        help="Number of genes")
    parser.add_argument("--n-de-up", type=int, default=25,
                        help="Number of upregulated DE genes")
    parser.add_argument("--n-de-down", type=int, default=25,
                        help="Number of downregulated DE genes")
    parser.add_argument("--fold-change", type=float, default=3.0,
                        help="Fold change for DE genes")
    parser.add_argument("--max-epochs", type=int, default=30,
                        help="Training epochs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # ── Step 1: Simulate data ─────────────────────────────────────────
    print("=" * 60)
    print("Step 1: Simulating two-group count data")
    print("=" * 60)

    adata, de_labels = simulate_two_group_counts(
        n_cells_per_group=args.n_cells // 2,
        n_genes=args.n_genes,
        n_de_up=args.n_de_up,
        n_de_down=args.n_de_down,
        de_fold_change=args.fold_change,
        seed=args.seed,
    )
    n_de = (de_labels != 0).sum()
    print(f"  Cells: {adata.n_obs} ({args.n_cells // 2} per group)")
    print(f"  Genes: {adata.n_vars} ({n_de} DE: {args.n_de_up} up, {args.n_de_down} down)")
    print(f"  Count range: [{adata.X.min():.0f}, {adata.X.max():.0f}]")

    # ── Step 2: Train scMAE ───────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("Step 2: Training scMAE")
    print("=" * 60)

    model = run_scmae_on_anndata(
        adata,
        group_col="group",
        de_labels=de_labels,
        # Architecture (small for this example)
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

    # ── Step 3: Differential expression ───────────────────────────────
    print(f"\n{'=' * 60}")
    print("Step 3: Running differential expression (B vs A)")
    print("=" * 60)

    de_results = scmae_differential_expression(
        model, adata,
        group_col="group",
        group1="B", group2="A",
        n_samples=500,
        delta=0.5,
        max_cells_per_group=500,
        verbose=True,
    )

    # ── Step 4: Evaluate ──────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("Step 4: Evaluating DE results against ground truth")
    print("=" * 60)

    # Top genes by Bayes Factor
    de_results["true_label"] = de_labels
    de_sorted = de_results.sort_values("bayes_factor", ascending=False)

    print("\nTop 20 genes by Bayes Factor:")
    print(de_sorted[["lfc_mean", "bayes_factor", "proba_de", "true_label"]].head(20).to_string())

    # Precision at top-k
    for k in [n_de, 2 * n_de]:
        top_k = de_sorted.head(k)
        n_correct = (top_k["true_label"] != 0).sum()
        print(f"\n  Precision@{k}: {n_correct}/{k} = {n_correct/k:.3f}")

    # AUC using proba_de as score
    try:
        from sklearn.metrics import roc_auc_score
        binary_labels = (de_labels != 0).astype(int)
        auc = roc_auc_score(binary_labels, de_results["proba_de"].values)
        print(f"  ROC-AUC (proba_de): {auc:.3f}")
    except ImportError:
        print("  (install scikit-learn for AUC computation)")

    # Save results
    output_path = "synthetic_de_results.csv"
    de_results.to_csv(output_path)
    print(f"\n  Results saved to: {output_path}")

    print(f"\n{'=' * 60}")
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
