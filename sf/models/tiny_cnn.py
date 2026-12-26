"""Small 3-layer 1D CNN on PCA-30 hyperspectral inputs (no dropout)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds for NumPy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)


class TinyCNN(nn.Module):
    """3-layer 1D CNN with no dropout, designed to be able to overfit small subsets."""

    def __init__(
        self,
        input_dim: int = 30,
        num_classes: int = 16,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {input_dim}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")

        set_seed(seed)
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * input_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        elif x.ndim != 3:
            raise ValueError(f"Expected 2D or 3D input tensor, got shape {tuple(x.shape)}")
        return self.net(x)


def main() -> int:
    model = TinyCNN(input_dim=30, num_classes=16, seed=42)
    dummy = torch.zeros((8, 30), dtype=torch.float32)
    logits = model(dummy)
    print(f"TinyCNN forward OK: input={tuple(dummy.shape)} -> logits={tuple(logits.shape)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
