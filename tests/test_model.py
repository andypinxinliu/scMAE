import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch


def test_encoder_output_shapes():
    """Encoder should return CLS [b, d_model] and sequence [b, l, d_model]."""
    from scmae.model import TransformerEncoder
    enc = TransformerEncoder(d_model=64, nhead=4, num_layers=2, dim_feedforward=128)
    b, l = 8, 50
    x = torch.randn(b, l)
    padding_mask = torch.zeros(b, l, dtype=torch.bool)
    padding_mask[:, 40:] = True

    cls_out, seq_out = enc(x, mask=None, padding_mask=padding_mask)
    assert cls_out.shape == (b, 64), f"CLS shape: expected (8, 64), got {cls_out.shape}"
    assert seq_out.shape == (b, l, 64), f"Seq shape: expected (8, 50, 64), got {seq_out.shape}"
    print("PASS: test_encoder_output_shapes")


def test_encoder_with_masking():
    """Encoder should work with random masking."""
    from scmae.model import TransformerEncoder
    enc = TransformerEncoder(d_model=64, nhead=4, num_layers=2, dim_feedforward=128)
    b, l = 8, 50
    x = torch.randn(b, l)
    mask = torch.zeros(b, l, dtype=torch.bool)
    mask[:, :10] = True  # mask first 10 cells

    cls_out, seq_out = enc(x, mask=mask)
    assert cls_out.shape == (b, 64)
    assert seq_out.shape == (b, l, 64)
    print("PASS: test_encoder_with_masking")


def test_decoder_output_shapes():
    """Decoder should return mu [b, l] and theta [b, l]."""
    from scmae.model import TransformerDecoder
    dec = TransformerDecoder(d_model=64, nhead=4, num_layers=2, dim_feedforward=128)
    b, l = 8, 50
    encoder_seq = torch.randn(b, l, 64)
    library_size = torch.ones(l) * 1000

    mu, theta = dec(encoder_seq, library_size)
    assert mu.shape == (b, l), f"mu shape: expected (8, 50), got {mu.shape}"
    assert theta.shape == (b, l), f"theta shape: expected (8, 50), got {theta.shape}"
    assert (mu > 0).all(), "mu should be positive"
    assert (theta > 0).all(), "theta should be positive"
    print("PASS: test_decoder_output_shapes")


def test_decoder_library_size_scaling():
    """Larger library size should produce larger mu."""
    from scmae.model import TransformerDecoder
    dec = TransformerDecoder(d_model=64, nhead=4, num_layers=2, dim_feedforward=128)
    b, l = 4, 20
    encoder_seq = torch.randn(b, l, 64)

    mu_small, _ = dec(encoder_seq, torch.ones(l) * 100)
    mu_large, _ = dec(encoder_seq, torch.ones(l) * 10000)
    assert mu_large.mean() > mu_small.mean(), "Larger library size should give larger mu"
    print("PASS: test_decoder_library_size_scaling")


def test_contrastive_head_shapes():
    """Contrastive head should output [b, d_contrastive] with unit norm."""
    from scmae.model import ContrastiveHead
    head = ContrastiveHead(d_model=64, d_contrastive=32)
    b = 8
    cls_tokens = torch.randn(b, 64)
    out = head(cls_tokens)
    assert out.shape == (b, 32), f"Expected (8, 32), got {out.shape}"
    norms = torch.norm(out, dim=-1)
    assert torch.allclose(norms, torch.ones(b), atol=1e-5), "Output should be unit normalized"
    print("PASS: test_contrastive_head_shapes")


def test_scmae_forward():
    """Full scMAE forward should return mu, theta, emb, mask."""
    from scmae.model import scMAE
    model = scMAE(d_model=64, nhead=4, enc_layers=2, dec_layers=1,
                  dim_feedforward=128, mask_ratio=0.5, d_contrastive=32)
    b, l = 8, 50
    x = torch.randn(b, l).abs()  # expression values (non-negative)
    lib_size = torch.ones(l) * 1000
    padding_mask = torch.zeros(b, l, dtype=torch.bool)
    padding_mask[:, 40:] = True

    mu, theta, emb, mask = model(x, lib_size, padding_mask=padding_mask)
    assert mu.shape == (b, l), f"mu: {mu.shape}"
    assert theta.shape == (b, l), f"theta: {theta.shape}"
    assert emb.shape == (b, 32), f"emb: {emb.shape}"
    assert mask.shape == (b, l), f"mask: {mask.shape}"
    assert mask.dtype == torch.bool
    print("PASS: test_scmae_forward")


def test_scmae_encode():
    """Encode (no masking) should return CLS and sequence."""
    from scmae.model import scMAE
    model = scMAE(d_model=64, nhead=4, enc_layers=2, dec_layers=1, dim_feedforward=128)
    b, l = 8, 50
    x = torch.randn(b, l).abs()

    cls_out, seq_out = model.encode(x)
    assert cls_out.shape == (b, 64)
    assert seq_out.shape == (b, l, 64)
    print("PASS: test_scmae_encode")


def test_scmae_gradient_flow():
    """Gradients should flow through the full model."""
    from scmae.model import scMAE
    model = scMAE(d_model=64, nhead=4, enc_layers=2, dec_layers=1, dim_feedforward=128)
    b, l = 4, 20
    x = torch.randn(b, l).abs()
    lib_size = torch.ones(l) * 1000

    mu, theta, emb, mask = model(x, lib_size)
    loss = mu.mean() + theta.mean() + emb.mean()
    loss.backward()

    has_grad = all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert has_grad, "All parameters should have gradients"
    print("PASS: test_scmae_gradient_flow")


if __name__ == '__main__':
    test_encoder_output_shapes()
    test_encoder_with_masking()
    test_decoder_output_shapes()
    test_decoder_library_size_scaling()
    test_contrastive_head_shapes()
    test_scmae_forward()
    test_scmae_encode()
    test_scmae_gradient_flow()
    print("\nAll model tests passed!")
