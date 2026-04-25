"""Training loop for scMAE with AMP and wandb support."""

import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader

from .model import scMAE
from .dataset import GeneExpressionDataset, MultiDatasetWrapper
from .losses import nb_reconstruction_loss, infonce_contrastive_loss, generate_pseudo_labels

# Optional wandb
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


def train_one_epoch(
    model, dataloader, optimizer, device='cpu',
    recon_weight=1.0, contrastive_weight=0.1,
    scaler=None,
    de_labels=None,  # deprecated; kept for backward compatibility
):
    """
    Train scMAE for one epoch.

    Parameters
    ----------
    model : scMAE
    dataloader : DataLoader emitting batch dicts from GeneExpressionDataset
        or MultiDatasetWrapper. Each batch carries its own per-gene
        `de_labels` tensor, so no global DE label array is needed.
    optimizer : torch optimizer
    device : str
    recon_weight, contrastive_weight : float
    scaler : torch.amp.GradScaler, optional — for mixed precision
    de_labels : **deprecated, ignored**. Older code used to pass a global
        per-gene DE label array here. The dataset now embeds `de_labels`
        directly in each batch, which is the only way to support
        multi-dataset training where each sub-dataset has its own
        label vocabulary. The argument is kept as a no-op for backward
        compatibility with existing external callers.

    Returns
    -------
    dict with reconstruction_loss, contrastive_loss, total_loss.
    """
    del de_labels  # backward-compat shim — see docstring
    model.train()
    total_recon = 0.0
    total_contrast = 0.0
    total_loss = 0.0
    n_batches = 0
    use_amp = scaler is not None

    for batch in dataloader:
        expr_A = batch['expr_A'].squeeze(0).to(device)
        expr_B = batch['expr_B'].squeeze(0).to(device)
        lib_A = batch['lib_size_A'].squeeze(0).to(device)
        lib_B = batch['lib_size_B'].squeeze(0).to(device)
        pad_A = batch['padding_mask_A'].squeeze(0).to(device)
        pad_B = batch['padding_mask_B'].squeeze(0).to(device)
        gene_idx = batch['gene_indices'].squeeze(0)
        de_batch_full = batch['de_labels'].squeeze(0)
        n_genes_batch = batch['n_genes_in_batch']
        if isinstance(n_genes_batch, torch.Tensor):
            n_genes_batch = n_genes_batch.item()

        valid = gene_idx >= 0
        if not valid.any():
            continue

        expr_A = expr_A[valid]
        expr_B = expr_B[valid]
        pad_A = pad_A[valid]
        pad_B = pad_B[valid]

        with torch.amp.autocast('cuda', enabled=use_amp):
            mu_A, theta_A, emb_A, mask_A = model(expr_A, lib_A, padding_mask=pad_A)
            mu_B, theta_B, emb_B, mask_B = model(expr_B, lib_B, padding_mask=pad_B)

            recon_A = nb_reconstruction_loss(expr_A, mu_A, theta_A, mask_A, pad_A)
            recon_B = nb_reconstruction_loss(expr_B, mu_B, theta_B, mask_B, pad_B)
            recon_loss = (recon_A + recon_B) / 2

            de_batch = de_batch_full[valid].long().to(device)
            contrast_loss = infonce_contrastive_loss(
                emb_A, emb_B, de_batch, temperature=model.temperature
            )

            loss = recon_weight * recon_loss + contrastive_weight * contrast_loss

        optimizer.zero_grad()
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_recon += recon_loss.item()
        total_contrast += contrast_loss.item()
        total_loss += loss.item()
        n_batches += 1

    if n_batches == 0:
        return {'reconstruction_loss': 0.0, 'contrastive_loss': 0.0, 'total_loss': 0.0}

    return {
        'reconstruction_loss': total_recon / n_batches,
        'contrastive_loss': total_contrast / n_batches,
        'total_loss': total_loss / n_batches,
    }


def run_scmae_on_anndata(
    adata, group_col='group', de_labels=None,
    d_model=128, nhead=8, enc_layers=4, dec_layers=2,
    dim_feedforward=512, dropout=0.1, mask_ratio=0.25,
    temperature=0.07, d_contrastive=64,
    max_epochs=100, gene_batch_size=32, learning_rate=1e-4,
    weight_decay=1e-5, recon_weight=1.0, contrastive_weight=0.1,
    early_stopping_patience=10, max_cells_per_group=None,
    device=None, verbose=True,
    use_wandb=False, wandb_project='scmae', wandb_run_name=None,
    initial_model=None,
):
    """
    Train scMAE on an AnnData object.

    Parameters
    ----------
    adata : anndata.AnnData
        Expression in adata.X (raw counts).
    group_col : str
        Column in adata.obs for group labels.
    de_labels : np.ndarray, optional
        Per-gene labels [n_genes]: 0=non-DE, 1=up, -1=down.
        If None, pseudo-labels are generated via Wilcoxon rank-sum.
    initial_model : scMAE, optional
        If provided, training starts from these weights (transfer / fine-
        tune from a pretrained checkpoint) instead of constructing a fresh
        model from the d_model / nhead / *_layers args. The initial model's
        positional-encoding buffers are expanded (if needed) to cover the
        largest per-group cell count in `adata`. Pass `max_epochs=0` to
        skip training entirely and return the pretrained model unchanged
        — useful for zero-shot inference after load_scmae().
    use_wandb : bool
        If True, log training metrics to wandb.
    wandb_project : str
        Wandb project name.
    wandb_run_name : str, optional
        Wandb run name.
    (other params: see docstring for model/training hyperparameters)

    Returns
    -------
    scMAE : trained model.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    X = adata.X
    if sp.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)
    n_cells, n_genes = X.shape

    group_labels = adata.obs[group_col].values

    if de_labels is None:
        if verbose:
            print("Generating pseudo DE labels via Wilcoxon rank-sum test...")
        de_labels = generate_pseudo_labels(X, group_labels)
        if verbose:
            n_de = (de_labels != 0).sum()
            print(f"  Pseudo-labels: {n_de} DE genes out of {n_genes}")

    de_labels = np.asarray(de_labels, dtype=int)

    dataset = GeneExpressionDataset(
        X, group_labels,
        gene_batch_size=gene_batch_size,
        max_cells_per_group=max_cells_per_group,
        de_labels=de_labels,
        shuffle_genes=True,
    )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0)

    # Use ORIGINAL cell counts for max_seq_len so the model can handle
    # full data at inference time (even if training subsamples cells)
    unique_groups = np.unique(group_labels)
    n_cells_per_group = [int((group_labels == g).sum()) for g in unique_groups]
    max_seq_len = max(n_cells_per_group)

    if initial_model is not None:
        # Fine-tune from a pretrained checkpoint. Reuse its weights and
        # grow the PE buffer if the new data has more cells than pretrain.
        model = initial_model.to(device)
        model.expand_seq_len(max_seq_len)
    else:
        model = scMAE(
            d_model=d_model, nhead=nhead, enc_layers=enc_layers, dec_layers=dec_layers,
            dim_feedforward=dim_feedforward, dropout=dropout, mask_ratio=mask_ratio,
            temperature=temperature, d_contrastive=d_contrastive, max_seq_len=max_seq_len,
        ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # AMP scaler for mixed precision on CUDA
    use_amp = device != 'cpu'
    scaler = torch.amp.GradScaler('cuda') if use_amp else None

    n_params = sum(p.numel() for p in model.parameters())

    # wandb init
    if use_wandb and HAS_WANDB:
        wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            config={
                'n_cells': n_cells, 'n_genes': n_genes,
                'd_model': d_model, 'nhead': nhead,
                'enc_layers': enc_layers, 'dec_layers': dec_layers,
                'dim_feedforward': dim_feedforward, 'dropout': dropout,
                'mask_ratio': mask_ratio, 'temperature': temperature,
                'd_contrastive': d_contrastive,
                'max_epochs': max_epochs, 'gene_batch_size': gene_batch_size,
                'learning_rate': learning_rate, 'weight_decay': weight_decay,
                'recon_weight': recon_weight, 'contrastive_weight': contrastive_weight,
                'n_params': n_params, 'device': device,
                'n_de_genes': int((de_labels != 0).sum()),
                'max_cells_per_group': max_cells_per_group,
            },
        )

    if verbose:
        print(f"Training scMAE: {n_cells} cells, {n_genes} genes, device={device}")
        print(f"  Parameters: {n_params:,}, AMP: {use_amp}")
        print(f"  Epochs: {max_epochs}, gene_batch_size: {gene_batch_size}")
        print(f"  Cells per group: A={dataset.n_A}, B={dataset.n_B}"
              + (f" (subsampled from max_cells_per_group={max_cells_per_group})" if max_cells_per_group else ""))

    best_loss = float('inf')
    patience_counter = 0
    losses = None
    epoch = -1

    for epoch in range(max_epochs):
        # Rotate to a fresh random cell subsample and a fresh random gene
        # order each epoch. Both are no-ops for small / sequential setups
        # but kick in for pooled multi-sim / multi-dataset training.
        if hasattr(dataset, "resample_cells"):
            dataset.resample_cells()
        if hasattr(dataset, "resample_genes"):
            dataset.resample_genes()

        losses = train_one_epoch(
            model, dataloader, optimizer, device=device,
            recon_weight=recon_weight, contrastive_weight=contrastive_weight,
            scaler=scaler,
        )

        # wandb log
        if use_wandb and HAS_WANDB:
            wandb.log({
                'epoch': epoch + 1,
                'train/reconstruction_loss': losses['reconstruction_loss'],
                'train/contrastive_loss': losses['contrastive_loss'],
                'train/total_loss': losses['total_loss'],
            })

        if verbose and (epoch + 1) % max(1, max_epochs // 10) == 0:
            print(f"  Epoch {epoch+1}/{max_epochs}: "
                  f"recon={losses['reconstruction_loss']:.4f} "
                  f"contrast={losses['contrastive_loss']:.4f} "
                  f"total={losses['total_loss']:.4f}")

        # Early stopping
        if early_stopping_patience is not None:
            if losses['total_loss'] < best_loss - 1e-4:
                best_loss = losses['total_loss']
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    if verbose:
                        print(f"  Early stopping at epoch {epoch+1}")
                    break

    if use_wandb and HAS_WANDB:
        if losses is not None:
            wandb.log({
                'train/final_loss': losses['total_loss'],
                'train/epochs_completed': epoch + 1,
            })
        wandb.finish()

    if verbose:
        if max_epochs == 0:
            print("max_epochs=0 — skipping training (zero-shot from "
                  "pretrained weights).")
        else:
            print("Training complete.")
    return model


def run_scmae_on_multidataset(
    dataset_specs,
    d_model=64, nhead=4, enc_layers=2, dec_layers=1,
    dim_feedforward=128, dropout=0.1, mask_ratio=0.25,
    temperature=0.07, d_contrastive=64,
    max_epochs=100, gene_batch_size=32, learning_rate=1e-3,
    weight_decay=1e-5, recon_weight=1.0, contrastive_weight=0.1,
    early_stopping_patience=10, max_cells_per_group=500,
    device=None, verbose=True,
    use_wandb=False, wandb_project="scmae-multidataset", wandb_run_name=None,
):
    """Train one scMAE model jointly on multiple heterogeneous sub-datasets.

    Each sub-dataset may have a **different number of genes**, **different
    number of cells**, and its own **DE label vocabulary**. The sub-datasets
    are wrapped in a `MultiDatasetWrapper` which routes each batch to its
    owner and forwards per-epoch cell/gene resampling. The model itself is
    gene-agnostic: it sees each `[gene_batch, n_cells]` tensor
    independently, so a single transformer trained this way can DE-test
    any sub-dataset from the pool (and, in principle, any unseen dataset
    with the same expression-scale semantics).

    Parameters
    ----------
    dataset_specs : list of dict
        Each entry describes one sub-dataset:
            {
                "adata"    : anndata.AnnData (cells x genes, raw counts in .X),
                "group_col": str,            # column in adata.obs with 2 groups
                "de_labels": np.ndarray[n_genes],  # or None
                "name"     : str,            # optional, for logging
            }
    max_cells_per_group : int, optional
        Shared cell cap for all sub-datasets. Each sub-dataset rotates its
        cell subsample each epoch independently.

    Other parameters match `run_scmae_on_anndata`.

    Returns
    -------
    scMAE : the single trained model.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if not dataset_specs:
        raise ValueError("dataset_specs must contain at least one entry")

    # --- Build sub-datasets ---
    sub_datasets = []
    max_seq_len = 0
    total_cells = 0
    total_genes = 0
    spec_names = []
    for i, spec in enumerate(dataset_specs):
        adata = spec["adata"]
        group_col = spec.get("group_col", "group")
        name = spec.get("name", f"ds{i}")
        spec_names.append(name)

        X = adata.X
        if sp.issparse(X):
            X = X.toarray()
        X = np.asarray(X, dtype=np.float32)
        n_cells, n_genes = X.shape

        group_labels = adata.obs[group_col].values
        de_labels_i = spec.get("de_labels")
        if de_labels_i is None:
            if verbose:
                print(f"[{name}] generating pseudo DE labels...")
            de_labels_i = generate_pseudo_labels(X, group_labels)
        de_labels_i = np.asarray(de_labels_i, dtype=int)

        sub = GeneExpressionDataset(
            X, group_labels,
            gene_batch_size=gene_batch_size,
            max_cells_per_group=max_cells_per_group,
            de_labels=de_labels_i,
            shuffle_genes=True,
        )
        sub_datasets.append(sub)

        # Positional-encoding buffer has to cover the largest per-group cell
        # count across every sub-dataset (so inference on the full unpooled
        # data still works after training).
        n_per_group = [int((group_labels == g).sum()) for g in np.unique(group_labels)]
        max_seq_len = max(max_seq_len, max(n_per_group))
        total_cells += n_cells
        total_genes = max(total_genes, n_genes)

        if verbose:
            print(f"[{name}] cells={n_cells}  genes={n_genes}  "
                  f"DE_up={(de_labels_i == 1).sum()}  "
                  f"DE_down={(de_labels_i == -1).sum()}")

    wrapper = MultiDatasetWrapper(sub_datasets)
    dataloader = DataLoader(wrapper, batch_size=1, shuffle=True, num_workers=0)

    # --- Model (sized for the largest sub-dataset) ---
    model = scMAE(
        d_model=d_model, nhead=nhead, enc_layers=enc_layers, dec_layers=dec_layers,
        dim_feedforward=dim_feedforward, dropout=dropout, mask_ratio=mask_ratio,
        temperature=temperature, d_contrastive=d_contrastive, max_seq_len=max_seq_len,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay,
    )
    use_amp = device != "cpu"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    n_params = sum(p.numel() for p in model.parameters())

    if use_wandb and HAS_WANDB:
        wandb.init(
            project=wandb_project, name=wandb_run_name,
            config={
                "n_subdatasets": len(sub_datasets),
                "subdataset_names": spec_names,
                "total_cells": total_cells,
                "max_genes": total_genes,
                "max_seq_len": max_seq_len,
                "d_model": d_model, "nhead": nhead,
                "enc_layers": enc_layers, "dec_layers": dec_layers,
                "dim_feedforward": dim_feedforward, "dropout": dropout,
                "mask_ratio": mask_ratio, "temperature": temperature,
                "d_contrastive": d_contrastive,
                "max_epochs": max_epochs, "gene_batch_size": gene_batch_size,
                "learning_rate": learning_rate, "weight_decay": weight_decay,
                "recon_weight": recon_weight,
                "contrastive_weight": contrastive_weight,
                "max_cells_per_group": max_cells_per_group,
                "n_params": n_params, "device": device,
            },
        )

    if verbose:
        print(f"Training scMAE jointly on {len(sub_datasets)} sub-datasets "
              f"({total_cells} total cells, max {total_genes} genes, "
              f"max_seq_len={max_seq_len}) on {device}")
        print(f"  Parameters: {n_params:,}, AMP: {use_amp}")
        print(f"  Epochs: {max_epochs}, gene_batch_size: {gene_batch_size}, "
              f"max_cells_per_group: {max_cells_per_group}")
        for name, sub in zip(spec_names, sub_datasets):
            print(f"  [{name}] len={len(sub)} batches/epoch, "
                  f"n_A_full={sub.n_A_full} n_B_full={sub.n_B_full}")

    # --- Train ---
    best_loss = float("inf")
    patience_counter = 0

    for epoch in range(max_epochs):
        wrapper.resample_cells()
        wrapper.resample_genes()

        losses = train_one_epoch(
            model, dataloader, optimizer, device=device,
            recon_weight=recon_weight, contrastive_weight=contrastive_weight,
            scaler=scaler,
        )

        if use_wandb and HAS_WANDB:
            wandb.log({
                "epoch": epoch + 1,
                "train/reconstruction_loss": losses["reconstruction_loss"],
                "train/contrastive_loss": losses["contrastive_loss"],
                "train/total_loss": losses["total_loss"],
            })

        if verbose and (epoch + 1) % max(1, max_epochs // 10) == 0:
            print(f"  Epoch {epoch+1}/{max_epochs}: "
                  f"recon={losses['reconstruction_loss']:.4f} "
                  f"contrast={losses['contrastive_loss']:.4f} "
                  f"total={losses['total_loss']:.4f}")

        if early_stopping_patience is not None:
            if losses["total_loss"] < best_loss - 1e-4:
                best_loss = losses["total_loss"]
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    if verbose:
                        print(f"  Early stopping at epoch {epoch+1}")
                    break

    if use_wandb and HAS_WANDB:
        wandb.log({
            "train/final_loss": losses["total_loss"],
            "train/epochs_completed": epoch + 1,
        })
        wandb.finish()

    if verbose:
        print("Joint training complete.")
    return model
