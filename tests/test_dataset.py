import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch


def test_dataset_length():
    """Dataset length should be ceil(n_genes / gene_batch_size)."""
    from scmae.dataset import GeneExpressionDataset
    n_cells, n_genes = 100, 50
    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)
    group_labels = np.array(['A'] * 60 + ['B'] * 40)
    ds = GeneExpressionDataset(X, group_labels, gene_batch_size=16)
    expected = (50 + 16 - 1) // 16  # = 4
    assert len(ds) == expected, f"Expected {expected} batches, got {len(ds)}"
    print("PASS: test_dataset_length")


def test_dataset_batch_shapes():
    """Each batch should have correct tensor shapes."""
    from scmae.dataset import GeneExpressionDataset
    n_cells, n_genes = 100, 50
    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)
    group_labels = np.array(['A'] * 60 + ['B'] * 40)
    ds = GeneExpressionDataset(X, group_labels, gene_batch_size=16)

    batch = ds[0]
    gbs = 16
    n_A, n_B = 60, 40

    assert batch['expr_A'].shape == (gbs, n_A), f"expr_A: {batch['expr_A'].shape}"
    assert batch['expr_B'].shape == (gbs, n_B), f"expr_B: {batch['expr_B'].shape}"
    assert batch['lib_size_A'].shape == (n_A,), f"lib_size_A: {batch['lib_size_A'].shape}"
    assert batch['lib_size_B'].shape == (n_B,), f"lib_size_B: {batch['lib_size_B'].shape}"
    assert batch['padding_mask_A'].shape == (gbs, n_A), f"pad_A: {batch['padding_mask_A'].shape}"
    assert batch['padding_mask_B'].shape == (gbs, n_B), f"pad_B: {batch['padding_mask_B'].shape}"
    assert batch['gene_indices'].shape == (gbs,)
    print("PASS: test_dataset_batch_shapes")


def test_dataset_raw_counts():
    """Dataset should store raw counts (no log-transform).

    Uses `shuffle_genes=False` so the gene order matches the input X and
    the positional asserts stay meaningful.
    """
    from scmae.dataset import GeneExpressionDataset
    X = np.array([[10, 20], [30, 40], [50, 60]], dtype=np.float32)
    group_labels = np.array(['A', 'A', 'B'])
    ds = GeneExpressionDataset(X, group_labels, gene_batch_size=2,
                                shuffle_genes=False)
    batch = ds[0]
    # Gene 0, group A cells are [10, 30], group B is [50]
    expr_A = batch['expr_A']  # [2, 2] (2 genes, 2 cells in A)
    assert expr_A[0, 0].item() == 10.0, f"Expected 10, got {expr_A[0, 0].item()}"
    assert expr_A[0, 1].item() == 30.0, f"Expected 30, got {expr_A[0, 1].item()}"
    print("PASS: test_dataset_raw_counts")


def test_dataset_library_size():
    """Library size should be sum of expression across genes per cell."""
    from scmae.dataset import GeneExpressionDataset
    X = np.array([[10, 20], [30, 40], [50, 60]], dtype=np.float32)
    group_labels = np.array(['A', 'A', 'B'])
    ds = GeneExpressionDataset(X, group_labels, gene_batch_size=2)
    batch = ds[0]
    # Cell 0 (group A): 10 + 20 = 30
    # Cell 1 (group A): 30 + 40 = 70
    assert batch['lib_size_A'][0].item() == 30.0
    assert batch['lib_size_A'][1].item() == 70.0
    # Cell 2 (group B): 50 + 60 = 110
    assert batch['lib_size_B'][0].item() == 110.0
    print("PASS: test_dataset_library_size")


def test_dataset_last_batch_padding():
    """Last batch should pad genes if n_genes % gene_batch_size != 0."""
    from scmae.dataset import GeneExpressionDataset
    n_cells, n_genes = 50, 35  # 35 genes, batch=16 -> last batch has 3 genes
    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)
    group_labels = np.array(['A'] * 25 + ['B'] * 25)
    ds = GeneExpressionDataset(X, group_labels, gene_batch_size=16)

    last_batch = ds[len(ds) - 1]
    assert last_batch['n_genes_in_batch'] == 3, f"Expected 3, got {last_batch['n_genes_in_batch']}"
    # gene_indices should have padding (-1)
    assert (last_batch['gene_indices'][3:] == -1).all()
    print("PASS: test_dataset_last_batch_padding")


def test_resample_genes_covers_every_gene():
    """Random gene shuffling should still yield every gene exactly once per epoch."""
    from scmae.dataset import GeneExpressionDataset
    n_cells, n_genes = 40, 50
    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)
    group_labels = np.array(['A'] * 20 + ['B'] * 20)
    ds = GeneExpressionDataset(X, group_labels, gene_batch_size=16,
                                shuffle_genes=True)

    for trial in range(3):
        ds.resample_genes()
        seen = []
        for i in range(len(ds)):
            batch = ds[i]
            n_valid = int(batch['n_genes_in_batch'])
            seen.extend(batch['gene_indices'][:n_valid].tolist())
        assert sorted(seen) == list(range(n_genes)), (
            f"Trial {trial}: each gene should appear exactly once per epoch"
        )
    print("PASS: test_resample_genes_covers_every_gene")


def test_batch_carries_de_labels():
    """Batch dict should carry the DE label slice matching gene_indices."""
    from scmae.dataset import GeneExpressionDataset
    n_cells, n_genes = 20, 20
    X = np.random.poisson(5, (n_cells, n_genes)).astype(np.float32)
    group_labels = np.array(['A'] * 10 + ['B'] * 10)
    de = np.zeros(n_genes, dtype=np.int64)
    de[:5] = 1
    de[15:] = -1
    ds = GeneExpressionDataset(X, group_labels, gene_batch_size=20,
                                de_labels=de, shuffle_genes=True)
    batch = ds[0]
    gene_idx = batch['gene_indices'].numpy()
    de_batch = batch['de_labels'].numpy()
    n_valid = int(batch['n_genes_in_batch'])
    expected = de[gene_idx[:n_valid]]
    assert (de_batch[:n_valid] == expected).all(), "de_labels must track gene_indices"
    print("PASS: test_batch_carries_de_labels")


def test_multi_dataset_wrapper():
    """MultiDatasetWrapper should route indices, forward resample calls,
    and correctly carry per-sub-dataset de_labels."""
    from scmae.dataset import GeneExpressionDataset, MultiDatasetWrapper

    np.random.seed(0)
    # Sub-dataset 1: 60 cells, 40 genes
    X1 = np.random.poisson(5, (60, 40)).astype(np.float32)
    g1 = np.array(['A'] * 30 + ['B'] * 30)
    de1 = np.zeros(40, dtype=np.int64); de1[:4] = 1
    # Sub-dataset 2: 50 cells, 25 genes (DIFFERENT sizes on purpose)
    X2 = np.random.poisson(3, (50, 25)).astype(np.float32)
    g2 = np.array(['A'] * 25 + ['B'] * 25)
    de2 = np.zeros(25, dtype=np.int64); de2[-3:] = -1

    ds1 = GeneExpressionDataset(X1, g1, gene_batch_size=16, de_labels=de1)
    ds2 = GeneExpressionDataset(X2, g2, gene_batch_size=16, de_labels=de2)
    wrapper = MultiDatasetWrapper([ds1, ds2])

    expected_len = len(ds1) + len(ds2)
    assert len(wrapper) == expected_len

    # Walk every batch; each gene in its owning sub-dataset should show up
    # exactly once per epoch.
    seen_ds1 = []
    seen_ds2 = []
    for i in range(len(wrapper)):
        batch = wrapper[i]
        n_valid = int(batch['n_genes_in_batch'])
        gene_idx = batch['gene_indices'].numpy()[:n_valid]
        n_cells_A = int(batch['expr_A'].shape[1])
        if n_cells_A == ds1.n_A:
            seen_ds1.extend(gene_idx.tolist())
        else:
            seen_ds2.extend(gene_idx.tolist())
    assert sorted(seen_ds1) == list(range(40))
    assert sorted(seen_ds2) == list(range(25))

    # Forward resample_* to every sub-dataset
    old_order_1 = ds1.gene_order.copy()
    old_order_2 = ds2.gene_order.copy()
    wrapper.resample_genes()
    # Very unlikely to be exactly the same permutation twice; if it is,
    # try again.
    for _ in range(5):
        if not (np.array_equal(old_order_1, ds1.gene_order)
                and np.array_equal(old_order_2, ds2.gene_order)):
            break
        wrapper.resample_genes()
    assert not np.array_equal(old_order_1, ds1.gene_order) or \
           not np.array_equal(old_order_2, ds2.gene_order)
    print("PASS: test_multi_dataset_wrapper")


if __name__ == '__main__':
    test_dataset_length()
    test_dataset_batch_shapes()
    test_dataset_raw_counts()
    test_dataset_library_size()
    test_dataset_last_batch_padding()
    test_resample_genes_covers_every_gene()
    test_batch_carries_de_labels()
    test_multi_dataset_wrapper()
    print("\nAll dataset tests passed!")
