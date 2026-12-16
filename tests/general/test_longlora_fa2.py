# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from torch import nn
from transformers.models.llama.modeling_llama import LlamaAttention, LlamaConfig
from unittest.mock import Mock, patch

from swift.tuners.longlora.llama import replace_llama_attn


def _attention(module, q, k, v, mask, **kwargs):
    keep = torch.ones(q.size(-2), q.size(-2), dtype=torch.bool).tril()
    if mask is not None:
        keep = keep & mask[:, None, None, :] & mask[:, None, :, None]
    output = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=keep, enable_gqa=True)
    return output.transpose(1, 2), None


def test_shifted_groups_and_cache():
    config = LlamaConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    config.group_size_ratio = 0.25
    config._attn_implementation = 'flash_attention_2'
    model = nn.Module()
    model.config = config
    model.layers = nn.ModuleList([nn.Module()])
    attn = model.layers[0].self_attn = LlamaAttention(config, layer_idx=0)
    if hasattr(attn, 'num_heads'):
        pytest.skip('Legacy LlamaAttention')
    with patch('torch.cuda.get_device_capability', return_value=(8, 0)):
        replace_llama_attn(model)
        replace_llama_attn(model)
    x = torch.randn(2, 16, 32, requires_grad=True)
    pos = (torch.ones(2, 16, 8), torch.zeros(2, 16, 8))
    mask = torch.stack([torch.arange(16) < 5, torch.arange(16) >= 3])
    with patch('transformers.integrations.flash_attention.flash_attention_forward', _attention):
        out, _ = attn(x, position_embeddings=pos, attention_mask=mask)
    # Reference in original token coordinates, with one dense causal mask per head.
    offset = (torch.arange(16) - torch.tensor([0, 0, 2, 2])[:, None]) % 16
    query, key = offset[:, :, None], offset[:, None, :]
    keep = (query // 4 == key // 4) & (query >= key)
    keep = keep & mask[:, None, None, :] & mask[:, None, :, None]
    q, k, v = [proj(x).view(2, 16, -1, 8).transpose(1, 2) for proj in (attn.q_proj, attn.k_proj, attn.v_proj)]
    ref = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=keep, enable_gqa=True)
    ref = attn.o_proj(ref.transpose(1, 2).reshape_as(x))
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(torch.autograd.grad(out.sum(), x)[0], torch.autograd.grad(ref.sum(), x)[0])
    attn.eval()
    original = attn._longlora_original_forward
    assert original.__func__ is LlamaAttention.forward
    attn._longlora_original_forward = Mock()
    cache = object()
    attn(x, position_embeddings=pos, past_key_values=cache)
    assert attn._longlora_original_forward.call_args.kwargs['past_key_values'] is cache
