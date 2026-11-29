"""MultiheadAttention matches a manual reference and ignores padded keys."""

import math

import pytest
import torch
import torch.nn.functional as F

from stok.models.attention import MultiheadAttention
from stok.models.blocks import EncoderBlock
from stok.models.encoder import Encoder
from stok.models.rope import RotaryEmbedding, apply_rope


def attention():
    torch.manual_seed(42)
    attn = MultiheadAttention(64, 4, 0.0, RotaryEmbedding(base=10000.0))
    return attn.eval()


def reference(attn, x, padding):
    B, L, _ = x.shape
    q, k, v = (
        t.view(B, L, attn.n_heads, attn.head_dim).transpose(1, 2)
        for t in attn.qkv(x).chunk(3, dim=-1)
    )
    cos, sin = attn.rope.get_cos_sin(
        seq_len=L, head_dim=attn.head_dim, device=x.device, dtype=x.dtype
    )
    q, k = apply_rope(q, k, cos, sin)
    scores = q @ k.transpose(-2, -1) / math.sqrt(attn.head_dim)
    scores = scores.masked_fill(padding[:, None, None, :], float("-inf"))
    y = F.softmax(scores, dim=-1) @ v
    return attn.out(y.transpose(1, 2).reshape(B, L, -1))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sdpa_matches_manual_attention_with_padding(dtype):
    attn = attention().to(dtype)
    x = torch.randn(2, 16, 64, dtype=dtype)
    padding = torch.zeros(2, 16, dtype=torch.bool)
    padding[0, -3:] = True
    tol = 1e-5 if dtype == torch.float32 else 0.02
    torch.testing.assert_close(
        attn(x, key_padding_mask=padding),
        reference(attn, x, padding),
        atol=tol,
        rtol=tol,
    )


def test_padded_keys_do_not_change_unpadded_outputs():
    encoder = Encoder(64, 4, 2, 0.0, 0.0).eval()
    x = torch.randn(1, 10, 64)
    padding = torch.zeros(1, 10, dtype=torch.bool)
    padding[:, -4:] = True
    changed = x.clone()
    changed[:, -4:] = torch.randn(1, 4, 64)
    torch.testing.assert_close(
        encoder(x, key_padding_mask=padding)[:, :-4],
        encoder(changed, key_padding_mask=padding)[:, :-4],
    )


@pytest.mark.parametrize("dtype,atol", [(torch.bfloat16, 1e-2), (torch.float16, 1e-3)])
def test_rope_reduced_precision_preserves_long_positions(dtype, atol):
    seq_len, head_dim, base = 1280, 64, 10000.0
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    )
    angles = torch.arange(seq_len, dtype=torch.float64)[:, None] * inv_freq[None, :]
    emb = torch.cat([angles, angles], dim=-1)
    expected_cos = emb.cos()[None, None, :, :].float()
    expected_sin = emb.sin()[None, None, :, :].float()

    rope = RotaryEmbedding(base=base)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        cos, sin = rope.get_cos_sin(
            seq_len=seq_len, head_dim=head_dim, device=torch.device("cpu"), dtype=dtype
        )

    assert cos.dtype == dtype and sin.dtype == dtype
    torch.testing.assert_close(cos.float(), expected_cos, atol=atol, rtol=0.0)
    torch.testing.assert_close(sin.float(), expected_sin, atol=atol, rtol=0.0)
    unique_positions = torch.unique(
        torch.cat([cos[0, 0], sin[0, 0]], dim=-1), dim=0
    ).shape[0]
    assert unique_positions == seq_len


def test_encoder_block_applies_mlp_dropout_once():
    torch.manual_seed(0)
    block = EncoderBlock(
        d_model=256,
        n_heads=4,
        attn_dropout=0.0,
        resid_dropout=0.25,
        rope=RotaryEmbedding(),
    ).train()
    with torch.no_grad():
        block.attn.out.weight.zero_()
    x = torch.randn(16, 128, 256)
    mlp_delta = block(x) - x
    zero_fraction = float((mlp_delta == 0).float().mean())
    assert abs(zero_fraction - 0.25) < 0.01
    block.eval()
    no_drop = EncoderBlock(
        d_model=256,
        n_heads=4,
        attn_dropout=0.0,
        resid_dropout=0.0,
        rope=RotaryEmbedding(),
    ).eval()
    no_drop.load_state_dict(block.state_dict())
    assert torch.equal(block(x), no_drop(x))
