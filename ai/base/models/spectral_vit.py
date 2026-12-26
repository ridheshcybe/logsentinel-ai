"""Gate 1 T2: Wavelength-conditioned tokenizer and shared SpectralViT encoder."""

from __future__ import annotations

import math

import torch
from torch import nn


class WavelengthTokenizer(nn.Module):
    """Maps variable-length spectra (B, C) + wavelengths (C,) to fixed (B, T, D) tokens."""

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        num_tokens: int = 16,
        num_freqs: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_tokens = num_tokens
        self.num_freqs = num_freqs

        freqs = (2.0 ** torch.arange(num_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=True)

        in_dim = 1 + 2 * num_freqs
        self.band_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.queries = nn.Parameter(torch.randn(1, num_tokens, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.out_norm = nn.LayerNorm(d_model)

    def _fourier_encode(self, wavelengths: torch.Tensor) -> torch.Tensor:
        """Encode normalized wavelengths (C,) in [0, 1] -> (C, 2 * num_freqs)."""
        angles = wavelengths.unsqueeze(-1) * self.freqs.unsqueeze(0)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(self, x: torch.Tensor, wavelengths: torch.Tensor) -> torch.Tensor:
        """Tokenize batch x of shape (B, C) conditioned on normalized wavelengths (C,)."""
        if x.ndim != 2:
            raise ValueError(f"Expected x of shape (B, C), got {tuple(x.shape)}")
        if wavelengths.ndim != 1 or wavelengths.shape[0] != x.shape[1]:
            raise ValueError(
                f"wavelengths shape {tuple(wavelengths.shape)} must match bands C={x.shape[1]}"
            )

        batch_size = x.shape[0]
        wl_feat = self._fourier_encode(wavelengths)  # (C, 2F)
        wl_feat = wl_feat.unsqueeze(0).expand(batch_size, -1, -1)  # (B, C, 2F)
        band_in = torch.cat([x.unsqueeze(-1), wl_feat], dim=-1)  # (B, C, 1 + 2F)
        kv = self.band_proj(band_in)  # (B, C, D)

        q = self.queries.expand(batch_size, -1, -1)  # (B, T, D)
        tokens, _ = self.cross_attn(q, kv, kv, need_weights=False)
        return self.out_norm(tokens + q)


class SpectralViT(nn.Module):
    """Wavelength-conditioned ViT supporting Salinas (204) and Indian Pines (200) with same weights."""

    def __init__(
        self,
        num_classes: int = 16,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        num_tokens: int = 16,
        num_freqs: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.tokenizer = WavelengthTokenizer(
            d_model=d_model,
            n_heads=n_heads,
            num_tokens=num_tokens,
            num_freqs=num_freqs,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def encode(self, x: torch.Tensor, wavelengths: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(x, wavelengths)
        encoded = self.encoder(tokens)
        return self.norm(encoded.mean(dim=1))

    def forward(self, x: torch.Tensor, wavelengths: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x, wavelengths))
