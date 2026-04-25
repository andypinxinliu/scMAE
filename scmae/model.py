"""scMAE model: Transformer encoder/decoder with contrastive head."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for variable-length sequences."""

    def __init__(self, d_model, max_len=10000):
        super().__init__()
        self.d_model = d_model
        self._build_pe(max_len)

    def _build_pe(self, max_len):
        """(Re)build the PE buffer to cover `max_len` positions.

        Sinusoidal PE is fully deterministic, so this has no parameters and
        can be called at any time to grow the buffer when needed.
        """
        pe = torch.zeros(max_len, self.d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2).float()
            * (-math.log(10000.0) / self.d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        # `register_buffer` handles both the first-time registration and
        # later replacement (overwrites the existing buffer in place).
        self.register_buffer("pe", pe)

    def expand_to(self, new_max_len):
        """Grow the PE buffer so it covers at least `new_max_len` positions.

        No-op when the current buffer is already large enough. Used at
        inference time when a pretrained model is applied to data with
        more cells than any sequence it saw during pretraining.
        """
        cur = int(self.pe.shape[1])
        if new_max_len <= cur:
            return
        # Preserve the device of the existing buffer
        device = self.pe.device
        self._build_pe(new_max_len)
        self.pe = self.pe.to(device)

    def forward(self, x):
        """x: [b, l, d_model] -> [b, l, d_model]."""
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            self.expand_to(seq_len)
        return x + self.pe[:, :seq_len, :]


class TransformerEncoder(nn.Module):
    """
    Gene-centric encoder. Each gene processes its cell sequence independently.

    Input: [b=genes, l=cells] scalar expression per cell.
    Output: CLS token [b, d_model] + full sequence [b, l, d_model].
    """

    def __init__(
        self, d_model=128, nhead=8, num_layers=4, dim_feedforward=512,
        dropout=0.1, max_seq_len=10000,
    ):
        super().__init__()
        self.d_model = d_model
        self.input_proj = nn.Linear(1, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_seq_len + 1)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None, padding_mask=None):
        """
        Parameters
        ----------
        x : Tensor [b, l]
        mask : Tensor [b, l], optional — True = masked cell.
        padding_mask : Tensor [b, l], optional — True = padding.

        Returns
        -------
        cls_out : Tensor [b, d_model]
        seq_out : Tensor [b, l, d_model]
        """
        b, l = x.shape

        # Log-transform for numerical stability (raw counts can be very large)
        h = self.input_proj(torch.log1p(x).unsqueeze(-1))  # [b, l, d_model]

        # Replace masked positions
        if mask is not None:
            mask_tok = self.mask_token.expand(b, l, -1)
            h = torch.where(mask.unsqueeze(-1), mask_tok, h)

        # Prepend CLS
        cls = self.cls_token.expand(b, -1, -1)
        h = torch.cat([cls, h], dim=1)  # [b, 1+l, d_model]
        h = self.pos_enc(h)

        # Build padding mask for transformer
        if padding_mask is not None:
            cls_pad = torch.zeros(b, 1, dtype=torch.bool, device=x.device)
            src_key_padding_mask = torch.cat([cls_pad, padding_mask], dim=1)
        else:
            src_key_padding_mask = None

        h = self.transformer(h, src_key_padding_mask=src_key_padding_mask)
        h = self.norm(h)

        return h[:, 0, :], h[:, 1:, :]  # cls, sequence


class TransformerDecoder(nn.Module):
    """
    Decoder producing NB parameters (mu, theta) per cell.

    mu is scaled by library size: mu = softplus(raw) * library_size.
    """

    def __init__(
        self, d_model=128, nhead=8, num_layers=2, dim_feedforward=512,
        dropout=0.1, max_seq_len=10000,
    ):
        super().__init__()
        self.d_model = d_model
        self.pos_enc = PositionalEncoding(d_model, max_len=max_seq_len + 1)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.mu_head = nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.GELU(),
            nn.Linear(dim_feedforward, 1), nn.Softplus(),
        )
        self.theta_head = nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.GELU(),
            nn.Linear(dim_feedforward, 1), nn.Softplus(),
        )

    def forward(self, encoder_seq, library_size, padding_mask=None):
        """
        Parameters
        ----------
        encoder_seq : Tensor [b, l, d_model]
        library_size : Tensor [l]
        padding_mask : Tensor [b, l], optional

        Returns
        -------
        mu : Tensor [b, l], theta : Tensor [b, l]
        """
        b, l, d = encoder_seq.shape
        # Offset PE by 1 to match encoder (CLS takes position 0)
        query = torch.zeros(b, l, d, device=encoder_seq.device)
        query = query + self.pos_enc.pe[:, 1:l+1, :]

        decoded = self.transformer(
            query, encoder_seq,
            tgt_key_padding_mask=padding_mask,
            memory_key_padding_mask=padding_mask,
        )

        rate = self.mu_head(decoded).squeeze(-1)      # [b, l]
        theta = self.theta_head(decoded).squeeze(-1)   # [b, l]
        mu = rate * library_size.unsqueeze(0)           # [b, l]

        return mu, theta


class ContrastiveHead(nn.Module):
    """Projects CLS token to L2-normalized contrastive space."""

    def __init__(self, d_model=128, d_contrastive=64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, d_contrastive),
        )

    def forward(self, cls_tokens):
        """cls_tokens: [b, d_model] -> [b, d_contrastive], unit normalized."""
        return F.normalize(self.proj(cls_tokens), dim=-1)


class scMAE(nn.Module):
    """
    Single-Cell Masked Autoencoder with Contrastive Learning.

    Gene-centric: [b=genes, l=cells]. Each gene independently processes
    its variable-length cell sequence through the transformer.
    """

    def __init__(
        self, d_model=128, nhead=8, enc_layers=4, dec_layers=2,
        dim_feedforward=512, dropout=0.1, mask_ratio=0.25,
        temperature=0.07, d_contrastive=64, max_seq_len=10000,
    ):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.temperature = temperature

        self.encoder = TransformerEncoder(
            d_model=d_model, nhead=nhead, num_layers=enc_layers,
            dim_feedforward=dim_feedforward, dropout=dropout,
            max_seq_len=max_seq_len,
        )
        self.decoder = TransformerDecoder(
            d_model=d_model, nhead=nhead, num_layers=dec_layers,
            dim_feedforward=dim_feedforward, dropout=dropout,
            max_seq_len=max_seq_len,
        )
        self.contrastive_head = ContrastiveHead(d_model, d_contrastive)

    def random_masking(self, x, padding_mask=None, mask_ratio=None):
        """
        Vectorized random Bernoulli mask for non-padded cells.

        Returns Tensor [b, l] bool, True = masked.
        """
        if mask_ratio is None:
            mask_ratio = self.mask_ratio
        # Vectorized: sample Bernoulli mask, then zero out padding positions
        mask = torch.rand(x.shape, device=x.device) < mask_ratio
        if padding_mask is not None:
            mask = mask & (~padding_mask)
        return mask

    def forward(self, x, library_size, mask=None, padding_mask=None):
        """
        Full forward: mask -> encode -> decode -> contrastive.

        Returns mu, theta, contrastive_emb, mask
        """
        if mask is None:
            mask = self.random_masking(x, padding_mask)
        cls_out, seq_out = self.encoder(x, mask=mask, padding_mask=padding_mask)
        mu, theta = self.decoder(seq_out, library_size, padding_mask=padding_mask)
        emb = self.contrastive_head(cls_out)
        return mu, theta, emb, mask

    def encode(self, x, padding_mask=None):
        """Encode without masking (for inference)."""
        return self.encoder(x, mask=None, padding_mask=padding_mask)

    def decode(self, seq_out, library_size, padding_mask=None):
        """Decode from encoder sequence output."""
        return self.decoder(seq_out, library_size, padding_mask=padding_mask)

    def expand_seq_len(self, max_cells_per_group):
        """Ensure the encoder/decoder PE buffers cover `max_cells_per_group`
        cells. No parameters are added — sinusoidal PE is deterministic.

        Call this right after `load_scmae(...)` when the target dataset
        has more cells per group than the pretraining data did.
        """
        # +1 for the CLS slot on the encoder side.
        needed = int(max_cells_per_group) + 1
        self.encoder.pos_enc.expand_to(needed)
        self.decoder.pos_enc.expand_to(needed)
