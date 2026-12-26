"""Single device helper for SentinelFusion: cuda > mps > cpu, float32 only."""

from __future__ import annotations

import torch


def get_device() -> torch.device:
    """Return the best available torch device (cuda > mps > cpu)."""
    torch.set_default_dtype(torch.float32)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
