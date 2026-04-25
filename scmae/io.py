"""Checkpoint save/load for scMAE.

Round-trips a state_dict alongside the architecture config so that a
saved model can be reconstructed with `load_scmae(path)` on a different
machine, without any external metadata file.

Typical usage:

    # --- pretrain ---
    model = run_scmae_on_multidataset(sub_specs, ...)
    save_scmae(model, "pretrained_models/scmae.pt",
               extra_config={"pretrain_datasets": ["Bacher", "Camp", "ENGEL"]})

    # --- apply ---
    model, cfg = load_scmae("pretrained_models/scmae.pt")
    # Optionally grow the positional-encoding buffer if the new data has
    # more cells per group than pretrain saw:
    model.expand_seq_len(new_max_cells_per_group)
    de = scmae_differential_expression(model, adata, ...)
"""

import os
from typing import Any, Dict, Optional, Tuple

import torch

from .model import scMAE


def _extract_config(model: scMAE) -> Dict[str, Any]:
    """Read architecture hyperparameters straight off a live scMAE instance.

    We keep this self-contained rather than depending on a stored attribute
    so that checkpoint save works regardless of how the model was created.
    """
    enc_layer0 = model.encoder.transformer.layers[0]
    d_model = model.encoder.d_model
    return {
        "d_model": d_model,
        "nhead": enc_layer0.self_attn.num_heads,
        "enc_layers": len(model.encoder.transformer.layers),
        "dec_layers": len(model.decoder.transformer.layers),
        "dim_feedforward": enc_layer0.linear1.out_features,
        # nn.TransformerEncoderLayer stores dropout on the self-attn module
        # and on the feedforward module (dropout, dropout1, dropout2). We
        # read the feedforward-side one since it's the one the constructor
        # gets to see.
        "dropout": enc_layer0.dropout.p,
        "mask_ratio": float(model.mask_ratio),
        "temperature": float(model.temperature),
        "d_contrastive": model.contrastive_head.proj[-1].out_features,
        # PE buffer width minus the CLS slot.
        "max_seq_len": int(model.encoder.pos_enc.pe.shape[1] - 1),
    }


def save_scmae(
    model: scMAE,
    path: str,
    extra_config: Optional[Dict[str, Any]] = None,
) -> None:
    """Save scMAE weights + architecture config as a single .pt file.

    Parameters
    ----------
    model : scMAE
        Trained model on any device.
    path : str
        Destination file path. Parent directories are created if missing.
    extra_config : dict, optional
        Arbitrary metadata to attach (dataset names, seed, git sha, etc.).
        Not used by `load_scmae`, but round-trips so you can inspect it.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    config = _extract_config(model)
    if extra_config:
        config["extra"] = dict(extra_config)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": config,
        "format_version": 1,
    }
    torch.save(payload, path)


def load_scmae(
    path: str,
    map_location: str = "cpu",
    strict: bool = True,
) -> Tuple[scMAE, Dict[str, Any]]:
    """Load an scMAE model + its saved config from a checkpoint file.

    Parameters
    ----------
    path : str
    map_location : str
        Passed to `torch.load`.
    strict : bool
        Passed to `load_state_dict`. Set False only if you know the
        architecture mismatches in a controlled way.

    Returns
    -------
    model : scMAE
        Reconstructed model with weights loaded. In eval mode by default.
    config : dict
        The full config dict that was saved, including any `extra` metadata.
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if "state_dict" not in ckpt or "config" not in ckpt:
        raise ValueError(
            f"{path} is not a valid scMAE checkpoint "
            f"(missing state_dict and/or config)"
        )
    cfg = dict(ckpt["config"])
    model = scMAE(
        d_model=cfg["d_model"],
        nhead=cfg["nhead"],
        enc_layers=cfg["enc_layers"],
        dec_layers=cfg["dec_layers"],
        dim_feedforward=cfg["dim_feedforward"],
        dropout=cfg.get("dropout", 0.1),
        mask_ratio=cfg.get("mask_ratio", 0.25),
        temperature=cfg.get("temperature", 0.07),
        d_contrastive=cfg.get("d_contrastive", 64),
        max_seq_len=cfg.get("max_seq_len", 10000),
    )
    model.load_state_dict(ckpt["state_dict"], strict=strict)
    model.eval()
    return model, cfg
