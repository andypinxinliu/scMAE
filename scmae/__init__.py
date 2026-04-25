# scmae/__init__.py
"""scMAE: Single-Cell Masked Autoencoder with Contrastive Learning."""

from .model import scMAE, TransformerEncoder, TransformerDecoder, ContrastiveHead
from .losses import nb_reconstruction_loss, infonce_contrastive_loss, generate_pseudo_labels
from .dataset import GeneExpressionDataset, MultiDatasetWrapper
from .training import train_one_epoch, run_scmae_on_anndata, run_scmae_on_multidataset
from .inference import scmae_differential_expression
from .calibration import permutation_calibrate, scmae_multigroup_de
from .io import save_scmae, load_scmae

__all__ = [
    'scMAE', 'TransformerEncoder', 'TransformerDecoder', 'ContrastiveHead',
    'nb_reconstruction_loss', 'infonce_contrastive_loss', 'generate_pseudo_labels',
    'GeneExpressionDataset', 'MultiDatasetWrapper',
    'train_one_epoch', 'run_scmae_on_anndata', 'run_scmae_on_multidataset',
    'scmae_differential_expression',
    'permutation_calibrate', 'scmae_multigroup_de',
    'save_scmae', 'load_scmae',
]
