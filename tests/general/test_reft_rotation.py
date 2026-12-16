# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from torch import nn

from swift.tuners.reft import _restore_householder_signs


def test_householder_rotation_after_adamw():
    layer = nn.utils.parametrizations.orthogonal(nn.Linear(4, 32, bias=False), orthogonal_map='householder')
    layer.parametrizations.weight[0].register_forward_pre_hook(_restore_householder_signs)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-3, weight_decay=0.1)
    layer(torch.randn(8, 4)).sum().backward()
    optimizer.step()
    raw = layer.parametrizations.weight.original
    stored = raw.detach().clone()
    w = layer.weight
    torch.testing.assert_close(w.T @ w, torch.eye(4), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(raw, stored, rtol=0, atol=0)
    optimizer.zero_grad()
    w.sum().backward()
    assert torch.isfinite(raw.grad).all() and raw.grad.count_nonzero() > 0
