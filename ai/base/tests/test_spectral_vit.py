"""Gate 1 T2 tests: same SpectralViT weights on Salinas (204) and Indian Pines (200)."""

from __future__ import annotations

import torch

from ai.base.data.wavelengths import (
    INDIAN_PINES_WAVELENGTHS_NM,
    SALINAS_WAVELENGTHS_NM,
    normalize_wavelengths,
)
from ai.base.device import get_device
from ai.base.models.spectral_vit import SpectralViT


def test_spectral_vit_shared_weights_salinas_and_indian_pines() -> None:
    torch.manual_seed(42)
    device = get_device()
    model = SpectralViT(num_classes=16, d_model=64, n_heads=4, n_layers=2).to(device)

    wl_sal = torch.from_numpy(normalize_wavelengths(SALINAS_WAVELENGTHS_NM)).to(device)
    wl_ip = torch.from_numpy(normalize_wavelengths(INDIAN_PINES_WAVELENGTHS_NM)).to(device)

    x_sal = torch.randn(8, 204, dtype=torch.float32, device=device)
    x_ip = torch.randn(8, 200, dtype=torch.float32, device=device)

    out_sal = model(x_sal, wl_sal)
    out_ip = model(x_ip, wl_ip)

    assert out_sal.shape == (8, 16) and out_sal.dtype == torch.float32
    assert out_ip.shape == (8, 16) and out_ip.dtype == torch.float32
    assert torch.isfinite(out_sal).all() and torch.isfinite(out_ip).all()

    loss = out_sal.sum() + out_ip.sum()
    loss.backward()
    assert model.tokenizer.queries.grad is not None
    assert model.head.weight.grad is not None
