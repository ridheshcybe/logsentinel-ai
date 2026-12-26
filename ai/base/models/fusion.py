"""Gate 3c: Multimodal optical+SAR fusion with modality dropout and learnable missing tokens."""

from __future__ import annotations

import torch
from torch import nn

from ai.base.models.spectral_vit import SpectralViT


class ModalityDropoutFusion(nn.Module):
    """Fuses SpectralViT optical features with SAR dB MLP features using modality dropout."""

    def __init__(
        self,
        *,
        sar_channels: int = 2,
        num_classes: int = 16,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        p_drop_opt: float = 0.25,
        p_drop_sar: float = 0.15,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_classes = num_classes
        self.p_drop_opt = p_drop_opt
        self.p_drop_sar = p_drop_sar

        self.opt_encoder = SpectralViT(
            num_classes=num_classes,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
        )
        self.sar_encoder = nn.Sequential(
            nn.Linear(sar_channels, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.missing_opt_token = nn.Parameter(torch.zeros(1, d_model))
        self.missing_sar_token = nn.Parameter(torch.zeros(1, d_model))

        self.gate = nn.Linear(d_model * 2, d_model)
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def _sample_training_masks(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Randomly drop optical or SAR per sample, never both."""
        r = torch.rand(batch_size, device=device)
        drop_opt = r < self.p_drop_opt
        drop_sar = (r >= self.p_drop_opt) & (r < (self.p_drop_opt + self.p_drop_sar))
        return ~drop_opt, ~drop_sar

    def forward(
        self,
        x_opt: torch.Tensor,
        wl_opt: torch.Tensor,
        x_sar: torch.Tensor,
        *,
        opt_mask: torch.Tensor | None = None,
        sar_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size = x_opt.shape[0]
        device = x_opt.device

        if opt_mask is None or sar_mask is None:
            if self.training:
                opt_mask, sar_mask = self._sample_training_masks(batch_size, device)
            else:
                if opt_mask is None:
                    opt_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
                if sar_mask is None:
                    sar_mask = torch.ones(batch_size, dtype=torch.bool, device=device)

        h_opt = self.opt_encoder.encode(x_opt, wl_opt)
        h_sar = self.sar_encoder(x_sar)

        miss_opt = self.missing_opt_token.expand(batch_size, -1)
        miss_sar = self.missing_sar_token.expand(batch_size, -1)

        h_opt = torch.where(opt_mask.unsqueeze(-1), h_opt, miss_opt)
        h_sar = torch.where(sar_mask.unsqueeze(-1), h_sar, miss_sar)

        alpha = torch.sigmoid(self.gate(torch.cat([h_opt, h_sar], dim=-1)))
        fused = self.out_norm(alpha * h_opt + (1.0 - alpha) * h_sar)
        return self.head(fused)
