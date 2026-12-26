"""Unit tests for Goal 2 masked spectral reconstruction and linear probe."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ai.base.models.spectral_vit import SpectralViT
from ai.base.scripts.run_gate2 import _linear_probe, masked_reconstruction_loss


def test_masked_reconstruction_and_linear_probe() -> None:
    torch.manual_seed(42)
    backbone = SpectralViT(num_classes=16, d_model=32, n_heads=4, n_layers=1, num_tokens=8, num_freqs=4)
    decoder = nn.Linear(32, 20)
    x = torch.randn(12, 20)
    wl = torch.linspace(0.0, 1.0, 20)

    loss = masked_reconstruction_loss(backbone, decoder, x, wl, mask_ratio=0.4)
    assert torch.isfinite(loss)
    assert float(loss.item()) >= 0.0
    loss.backward()

    y_tr = torch.randint(0, 16, (12,))
    y_te = np.random.default_rng(42).integers(0, 16, size=8)
    oa, mf1 = _linear_probe(backbone, x, y_tr, torch.randn(8, 20), y_te, wl, epochs=3, batch_size=6)
    assert 0.0 <= oa <= 1.0
    assert 0.0 <= mf1 <= 1.0
