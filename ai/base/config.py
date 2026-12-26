"""Configuration for SentinelFusion Gate 0 (ai/base/)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Immutable configuration holding local data paths, seed, and hyperparams."""

    salinas_cube_path: Path = Path("ai/base/data/raw/salinas/Salinas_corrected.mat")
    salinas_gt_path: Path = Path("ai/base/data/raw/salinas/Salinas_gt.mat")
    results_dir: Path = Path("ai/base/results")
    checkpoints_dir: Path = Path("ai/base/checkpoints")

    seed: int = 42
    num_bands: int = 204
    num_classes: int = 16
    train_ratio: float = 0.70
    buffer_cols: int = 9
    patch_size: int = 9

    def to_dict(self) -> dict[str, object]:
        raw = asdict(self)
        return {k: str(v) if isinstance(v, Path) else v for k, v in raw.items()}
