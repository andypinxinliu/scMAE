# scMAE

**Single-Cell Masked Autoencoder for Differential Expression Analysis**

scMAE is a gene-centric transformer that identifies differentially expressed genes between two conditions in single-cell RNA-seq data. Unlike conventional DE methods that test each gene independently, scMAE learns a shared encoder-decoder over all genes' cell-expression profiles, then uses posterior sampling to produce calibrated Bayes Factors and log fold changes.

---

## Overview

Standard single-cell DE methods (Wilcoxon, DESeq2, scVI) either ignore cross-gene structure or require a fixed gene vocabulary. scMAE takes a different approach:

- **Each gene is a sequence.** A gene's expression across cells is treated as a variable-length sequence of scalars. A shared transformer processes every gene identically — no gene embedding table, no fixed vocabulary.
- **Masked autoencoder pretraining.** During training, 25% of cells are randomly masked. The model learns to reconstruct the missing counts under a Negative Binomial likelihood, capturing the data's overdispersion.
- **Contrastive refinement.** An InfoNCE loss on per-gene CLS embeddings pushes DE genes apart from non-DE genes in representation space, improving downstream ranking.
- **Posterior sampling for DE.** At inference, Gaussian noise is injected into latent representations across many samples. The resulting distribution of log fold changes yields a Bayes Factor and a probability of differential expression per gene — no permutation test or asymptotic approximation required.

Because the architecture is gene-agnostic, a single trained model can be applied to any dataset regardless of gene count, cell count, or species.

---

## Installation

```bash
git clone https://github.com/andypinxinliu/scMAE.git
cd scMAE
conda create -n scmae python=3.10
conda activate scmae
pip install -e .
```

**Requirements:** Python >= 3.9, PyTorch >= 2.0, numpy, scipy, pandas, anndata, scanpy.

---

## Quick Start

### 10-line example

```python
import numpy as np
import anndata as ad
from scmae import run_scmae_on_anndata, scmae_differential_expression

# Any AnnData with raw counts and a two-level group column
adata = ad.AnnData(
    X=np.random.negative_binomial(5, 0.3, size=(200, 100)).astype(np.float32),
    obs={"group": ["A"] * 100 + ["B"] * 100},
)

# Train (takes ~30 seconds on CPU for this toy example)
model = run_scmae_on_anndata(adata, group_col="group", max_epochs=20)

# Differential expression: LFC = log2(B / A)
de = scmae_differential_expression(model, adata, group1="B", group2="A")

# Genes with Bayes Factor > 3
print(de[de["bayes_factor"] > 3].sort_values("bayes_factor", ascending=False))
```

### Runnable examples

```bash
# Synthetic data — no downloads, generates its own count matrix with known DE genes
python examples/synthetic_example.py

# PBMC 3k — downloads the standard 10x Genomics dataset (~5 MB) via scanpy,
# clusters into two groups, trains scMAE, and reports top DE genes
python examples/pbmc_example.py
```

---

## How It Works

```
                         TRAINING
                         ========

  Group A cells                     Group B cells
  [n_genes x n_A]                   [n_genes x n_B]
       |                                 |
       v                                 v
  +-----------+                     +-----------+
  | 25% mask  |                     | 25% mask  |
  +-----------+                     +-----------+
       |                                 |
       v                                 v
  +-----------+                     +-----------+
  | Encoder   |  (shared weights)   | Encoder   |
  | CLS + seq |                     | CLS + seq |
  +-----------+                     +-----------+
    |       |                         |       |
    v       v                         v       v
  CLS_A   seq_A                     CLS_B   seq_B
    |       |                         |       |
    |       v                         |       v
    |  +---------+                    |  +---------+
    |  | Decoder |                    |  | Decoder |
    |  | mu,theta|                    |  | mu,theta|
    |  +---------+                    |  +---------+
    |       |                         |       |
    |       v                         |       v
    |  NB recon loss                  |  NB recon loss
    |                                 |
    v                                 v
  +-------------------------------------------+
  |        InfoNCE contrastive loss            |
  |  (DE genes close, non-DE genes separate)   |
  +-------------------------------------------+


                        INFERENCE
                        =========

  For each posterior sample s = 1..N:
    1. Encode both groups (no masking)
    2. Add Gaussian noise to latent: z_s = z + eps
    3. Decode to get predicted rates: mu_A, mu_B
    4. LFC_s = log2(mean_rate_B / mean_rate_A)

  Aggregate over N samples:
    - lfc_mean   = mean(LFC_s)
    - proba_de   = fraction of |LFC_s| > delta
    - bayes_factor = proba_de / (1 - proba_de)
```

---

## API Reference

### Training

```python
from scmae import run_scmae_on_anndata

model = run_scmae_on_anndata(
    adata,                        # AnnData with raw counts in .X
    group_col="group",            # obs column with exactly 2 group labels
    de_labels=None,               # optional ground-truth labels; auto-generates pseudo-labels if None

    # Architecture
    d_model=64,                   # transformer hidden dimension
    nhead=4,                      # number of attention heads
    enc_layers=2,                 # encoder transformer layers
    dec_layers=1,                 # decoder transformer layers
    dim_feedforward=128,          # feedforward hidden dimension

    # Training
    max_epochs=50,                # max training epochs
    gene_batch_size=32,           # genes processed per forward pass
    learning_rate=1e-3,
    contrastive_weight=0.1,       # weight of InfoNCE loss relative to reconstruction
    max_cells_per_group=500,      # cell cap per group (O(n^2) attention cost)
    early_stopping_patience=10,   # stop if no improvement for N epochs
)
```

### Differential Expression

```python
from scmae import scmae_differential_expression

de = scmae_differential_expression(
    model, adata,
    group_col="group",
    group1="B", group2="A",       # LFC = log2(group2 / group1)
    n_samples=500,                # number of posterior samples
    noise_std=0.1,                # std of latent Gaussian noise
    delta=0.25,                   # LFC threshold for P(DE) / Bayes Factor
    max_cells_per_group=500,      # cell cap for inference (matches training)
)
```

**Output columns:**

| Column | Description |
|---|---|
| `lfc_mean` | Mean log2 fold change across posterior samples |
| `lfc_std` | Standard deviation of LFC samples |
| `lfc_median` | Median LFC |
| `proba_de` | P(DE) = fraction of samples where \|LFC\| > delta |
| `bayes_factor` | BF = P(DE) / P(not DE) |
| `is_de_fdr_0.05` | True if proba_de > 0.95 |
| `raw_mean1` | Mean raw expression in group 1 |
| `raw_mean2` | Mean raw expression in group 2 |

### Save / Load / Transfer

```python
from scmae import save_scmae, load_scmae

# Save a trained model (weights + architecture config in one .pt file)
save_scmae(model, "my_model.pt", extra_config={"dataset": "pbmc3k"})

# Load on a different machine or for a different dataset
model, config = load_scmae("my_model.pt")

# If the new dataset has more cells per group than training saw,
# expand the positional encoding buffer (no retraining needed):
model.expand_seq_len(2000)

# Fine-tune on new data (or set max_epochs=0 for zero-shot)
model = run_scmae_on_anndata(new_adata, initial_model=model, max_epochs=10)

# Run DE on the new data
de = scmae_differential_expression(model, new_adata, group1="treated", group2="control")
```

### Multi-Dataset Joint Training

Train a single model across multiple datasets with different gene/cell counts:

```python
from scmae import run_scmae_on_multidataset

model = run_scmae_on_multidataset([
    {"adata": adata_pbmc, "group_col": "condition", "name": "pbmc"},
    {"adata": adata_brain, "group_col": "region", "name": "brain"},
    {"adata": adata_tumor, "group_col": "response", "name": "tumor"},
], max_epochs=50, max_cells_per_group=500)
```

Each sub-dataset can have different numbers of genes and cells. The gene-centric architecture handles this natively -- no shared gene vocabulary is needed.

### Permutation Calibration

For rigorous FDR control, calibrate Bayes Factors against a permutation null:

```python
from scmae import permutation_calibrate

calibrated = permutation_calibrate(
    model, adata, de,
    n_permutations=100,           # shuffle group labels 100 times
    alpha=0.05,                   # significance level
)
# Adds: perm_p_value, perm_p_value_adj (BH-corrected), is_de_perm_0.05
```

---

## Project Structure

```
scmae/
  __init__.py          # Public API (19 symbols)
  model.py             # scMAE: Encoder, Decoder, ContrastiveHead, PositionalEncoding
  losses.py            # Negative Binomial likelihood, InfoNCE loss, pseudo-label generation
  dataset.py           # GeneExpressionDataset, MultiDatasetWrapper
  training.py          # train_one_epoch, run_scmae_on_anndata, run_scmae_on_multidataset
  inference.py         # scmae_differential_expression (posterior sampling)
  calibration.py       # permutation_calibrate, scmae_multigroup_de
  io.py                # save_scmae, load_scmae
examples/
  synthetic_example.py # Self-contained: simulate counts, train, DE, evaluate
  pbmc_example.py      # Public data: PBMC 3k via scanpy
tests/                 # 28 unit + integration tests

Sim_DE_pipeline_Bacher_ENGEL_Camp.Rmd  # R pipeline: simulated DE benchmark on Bacher/ENGEL/Camp + scVI/scMAE export
Real_cbmc_DE_analysis.Rmd              # R experiment: CBMC (SeuratData) two-cluster DE
Real_GSM2_age_DE_analysis.Rmd          # R experiment: GSM2 female age 40 vs 60 DE
```

---

## R Experiment Notebooks

The R Markdown files at the repo root reproduce the benchmark experiments comparing scMAE against Seurat's DE methods (Wilcoxon, negbinom, Poisson, LR, MAST) and DESeq2. Open them in RStudio and knit, or run chunk-by-chunk.

| File | Description |
|---|---|
| `Sim_DE_pipeline_Bacher_ENGEL_Camp.Rmd` | Multi-dataset simulated DE pipeline. Iterates over the `Bacher/`, `ENGEL/`, and `Camp/` simulation directories, runs Seurat DE methods on each setting, exports counts and group labels for scVI/scMAE, and stores DE results for cross-method comparison. |
| `Real_cbmc_DE_analysis.Rmd` | DE analysis on CBMC from `SeuratData`. Preprocess, run all Seurat DE tests + DESeq2 between two clusters, build Venn diagrams, and export matrices for scVI/scMAE. |
| `Real_GSM2_age_DE_analysis.Rmd` | DE analysis on the `real_world_dataset/GSM2` cohort, comparing female donors aged 40 vs 60. Same pipeline as the GSM age 50 vs 25 experiment, with outputs under `real_world_results/GSM2_F_age40_vs60`. |

**R requirements:** `Seurat`, `SeuratData`, `Matrix`, `DESeq2`, `MAST`, `VennDiagram`, `enrichR`, `pROC`, `PRROC`, `here`, `dplyr`, `ggplot2`.

---

## Tests

```bash
# Run all tests
pytest tests/

# Tests requiring anndata/scanpy skip gracefully if not installed
pytest tests/ -v
```

---

## License

MIT
