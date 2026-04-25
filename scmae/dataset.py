"""Gene-centric dataset for scMAE: batches genes, variable-length cell sequences."""

import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset


class GeneExpressionDataset(Dataset):
    """
    Gene expression dataset organized by genes.

    Each __getitem__ returns a batch of genes with expression values for
    cells in group A and group B, plus per-cell library sizes and the
    matching slice of per-gene DE labels.

    Gene batching is random: the gene order is permuted and refreshed each
    epoch by `resample_genes()`, so consecutive `__getitem__(idx)` calls
    return disjoint random subsets that together cover every gene exactly
    once per epoch. This matters because nothing in the architecture
    depends on gene adjacency — each gene is an independent sequence over
    cells.

    Cell subsampling is also rotated per epoch by `resample_cells()`.

    Stores raw counts (no normalization) for NB loss.
    """

    def __init__(
        self, X, group_labels, gene_batch_size=32,
        max_cells_per_group=None, de_labels=None, shuffle_genes=True,
    ):
        """
        Parameters
        ----------
        X : np.ndarray or sparse matrix
            Gene expression [n_cells, n_genes], raw counts.
        group_labels : np.ndarray
            Group assignments [n_cells], exactly 2 unique values.
        gene_batch_size : int
            Number of genes per batch.
        max_cells_per_group : int, optional
            If set, subsample each group to this many cells to reduce
            transformer sequence length. None = use all cells. When the full
            pool exceeds this cap, call `resample_cells()` between epochs to
            rotate through fresh cells.
        de_labels : np.ndarray [n_genes], optional
            Per-gene DE label in {-1, 0, 1} for the contrastive head.
            When None, all zeros (no DE supervision for this sub-dataset).
            The relevant slice is attached to every returned batch dict
            under the key 'de_labels' — so the training loop can handle
            multi-dataset batches without a global label array.
        shuffle_genes : bool
            If True (default), permute the gene order once at init and
            again every time `resample_genes()` is called. If False,
            genes are served in their natural index order — only useful
            for deterministic testing.
        """
        if sp.issparse(X):
            X = X.toarray()
        self.X = X.astype(np.float32)
        self.n_cells, self.n_genes = self.X.shape
        self.gene_batch_size = gene_batch_size
        self.max_cells_per_group = max_cells_per_group
        self.shuffle_genes = shuffle_genes

        # Per-gene DE labels (used by the contrastive head)
        if de_labels is None:
            self.de_labels = np.zeros(self.n_genes, dtype=np.int64)
        else:
            de_labels = np.asarray(de_labels, dtype=np.int64)
            if de_labels.shape[0] != self.n_genes:
                raise ValueError(
                    f"de_labels has {de_labels.shape[0]} entries but "
                    f"X has {self.n_genes} genes."
                )
            self.de_labels = de_labels

        # Gene order (permuted at init + every resample_genes() call)
        self.gene_order = np.arange(self.n_genes, dtype=np.int64)
        self.resample_genes()

        # Resolve groups
        group_labels = np.asarray(group_labels)
        unique = np.unique(group_labels)
        if len(unique) != 2:
            raise ValueError(f"Expected 2 groups, got {len(unique)}")
        self.group_names = unique

        mask_A = group_labels == unique[0]
        mask_B = group_labels == unique[1]

        # Keep the FULL pools so resample_cells() can rotate each epoch.
        self.X_A_full = self.X[mask_A]  # [n_A_full, n_genes]
        self.X_B_full = self.X[mask_B]  # [n_B_full, n_genes]
        self.n_A_full = self.X_A_full.shape[0]
        self.n_B_full = self.X_B_full.shape[0]

        # Initial subsample
        self.resample_cells()

    def resample_genes(self):
        """Reshuffle the gene order for the next epoch.

        No-op when `shuffle_genes=False`. Nothing in the scMAE architecture
        depends on gene adjacency (each gene is an independent sequence
        over cells), so permuting the order is free and gives the training
        loop random gene batches every epoch.
        """
        if self.shuffle_genes:
            self.gene_order = np.random.permutation(self.n_genes).astype(np.int64)

    def resample_cells(self):
        """Re-pick a random subset of cells from the full pool.

        No-op when `max_cells_per_group is None` or when the pool is smaller
        than the cap. Called once at init and (optionally) at the start of
        each epoch by the training loop — lets pooled multi-sim datasets
        rotate through different cells across epochs.
        """
        cap = self.max_cells_per_group
        if cap is not None and self.n_A_full > cap:
            idx_A = np.random.choice(self.n_A_full, cap, replace=False)
            X_A = self.X_A_full[idx_A]
        else:
            X_A = self.X_A_full

        if cap is not None and self.n_B_full > cap:
            idx_B = np.random.choice(self.n_B_full, cap, replace=False)
            X_B = self.X_B_full[idx_B]
        else:
            X_B = self.X_B_full

        self.X_A = X_A
        self.X_B = X_B
        self.n_A = self.X_A.shape[0]
        self.n_B = self.X_B.shape[0]

        # Library sizes
        self.lib_size_A = np.maximum(self.X_A.sum(axis=1), 1.0).astype(np.float32)
        self.lib_size_B = np.maximum(self.X_B.sum(axis=1), 1.0).astype(np.float32)

    def __len__(self):
        return (self.n_genes + self.gene_batch_size - 1) // self.gene_batch_size

    def __getitem__(self, idx):
        """
        Returns a dict with keys:

            expr_A         : Tensor [gene_batch, n_A]
            expr_B         : Tensor [gene_batch, n_B]
            lib_size_A     : Tensor [n_A]
            lib_size_B     : Tensor [n_B]
            padding_mask_A : Tensor [gene_batch, n_A] (always False)
            padding_mask_B : Tensor [gene_batch, n_B] (always False)
            gene_indices   : Tensor [gene_batch] — original gene ids
                             from the permuted order, -1 for padding
            de_labels      : Tensor [gene_batch] int64 — DE supervision
                             signal for the contrastive head, 0 for
                             padding positions
            n_genes_in_batch : int

        Genes for batch `idx` are `self.gene_order[idx*B : (idx+1)*B]`, so
        across an epoch every gene is seen exactly once but in random
        order (when `shuffle_genes=True`).
        """
        start = idx * self.gene_batch_size
        end = min(start + self.gene_batch_size, self.n_genes)
        # Genes in this batch, drawn from the (possibly permuted) order.
        sel = self.gene_order[start:end]
        n_genes_batch = len(sel)

        expr_A = self.X_A[:, sel].T.astype(np.float32, copy=False)  # [n_valid, n_A]
        expr_B = self.X_B[:, sel].T.astype(np.float32, copy=False)  # [n_valid, n_B]
        de_batch = self.de_labels[sel]                              # [n_valid]

        # Pad to gene_batch_size with zero expression, -1 gene id, 0 label.
        if n_genes_batch < self.gene_batch_size:
            pad = self.gene_batch_size - n_genes_batch
            expr_A = np.pad(expr_A, ((0, pad), (0, 0)), mode="constant")
            expr_B = np.pad(expr_B, ((0, pad), (0, 0)), mode="constant")
            gene_indices = np.concatenate(
                [sel, np.full(pad, -1, dtype=np.int64)]
            )
            de_batch = np.concatenate(
                [de_batch, np.zeros(pad, dtype=np.int64)]
            )
        else:
            gene_indices = sel.astype(np.int64, copy=False)
            de_batch = de_batch.astype(np.int64, copy=False)

        # No cell-level padding needed: all genes share the same cells per group
        padding_mask_A = np.zeros((self.gene_batch_size, self.n_A), dtype=bool)
        padding_mask_B = np.zeros((self.gene_batch_size, self.n_B), dtype=bool)

        return {
            "expr_A": torch.from_numpy(expr_A),
            "expr_B": torch.from_numpy(expr_B),
            "lib_size_A": torch.from_numpy(self.lib_size_A.copy()),
            "lib_size_B": torch.from_numpy(self.lib_size_B.copy()),
            "padding_mask_A": torch.from_numpy(padding_mask_A),
            "padding_mask_B": torch.from_numpy(padding_mask_B),
            "gene_indices": torch.from_numpy(gene_indices),
            "de_labels": torch.from_numpy(de_batch),
            "n_genes_in_batch": n_genes_batch,
        }


class MultiDatasetWrapper(Dataset):
    """Concatenate several GeneExpressionDatasets into one DataLoader-ready
    object. Each sub-dataset may have a different `n_genes`, `n_cells`, and
    `de_labels`. This is how we train one scMAE model on multiple datasets
    (e.g. Bacher + Camp + ENGEL, or multiple settings of the same dataset)
    without requiring any shared gene vocabulary.

    Mechanism
    ---------
    * `__len__` is the sum of sub-dataset lengths, so one epoch visits
      every gene-batch of every sub-dataset exactly once.
    * `__getitem__(idx)` routes to the right sub-dataset and returns its
      batch dict unchanged — `de_labels` is already carried inside the
      batch by the sub-dataset, so the training loop stays symmetric.
    * `resample_cells()` and `resample_genes()` forward to every
      sub-dataset, so each epoch the cell subsample and gene order are
      both refreshed per sub-dataset.
    * Batches from different sub-datasets have different `n_cells` per
      group; this is fine because the DataLoader is used with
      `batch_size=1` (the "batch" is the gene dimension inside the item).

    Cross-sub-dataset shuffling happens via the DataLoader's top-level
    `shuffle=True`, so gene batches from all sub-datasets are interleaved
    throughout the epoch rather than processed in large contiguous blocks.
    """

    def __init__(self, datasets):
        self.datasets = list(datasets)
        if not self.datasets:
            raise ValueError("MultiDatasetWrapper requires at least one sub-dataset")
        lens = np.array([len(d) for d in self.datasets], dtype=np.int64)
        self.cum_lens = np.concatenate([[0], np.cumsum(lens)])

    def __len__(self):
        return int(self.cum_lens[-1])

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        # np.searchsorted on the upper-bound array returns which sub-dataset
        # owns this global index.
        sub = int(np.searchsorted(self.cum_lens[1:], idx, side="right"))
        local_idx = idx - int(self.cum_lens[sub])
        return self.datasets[sub][local_idx]

    def resample_cells(self):
        for d in self.datasets:
            if hasattr(d, "resample_cells"):
                d.resample_cells()

    def resample_genes(self):
        for d in self.datasets:
            if hasattr(d, "resample_genes"):
                d.resample_genes()
