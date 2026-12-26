"""Configuration for SentinelFusion Gate 0."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Immutable configuration holding local data paths, seed, and hyperparams."""

    # Local raw data and output paths (no network calls at runtime)
    raw_data_dir: Path = Path("sf/data/raw")
    salinas_cube_path: Path = Path("sf/data/raw/Salinas_corrected.mat")
    salinas_gt_path: Path = Path("sf/data/raw/Salinas_gt.mat")
    results_dir: Path = Path("sf/results")

    # Reproducibility
    seed: int = 42

    # Spatial block split parameters (never random pixel split)
    block_size: int = 16
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    test_ratio: float = 0.2

    # Dataset, model, and training hyperparameters
    num_bands: int = 204
    num_classes: int = 16
    patch_size: int = 5
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 50

    def __post_init__(self) -> None:
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")
        if self.patch_size < 1 or self.patch_size % 2 == 0:
            raise ValueError(
                f"patch_size must be a positive odd integer, got {self.patch_size}"
            )
        if not (self.train_ratio > 0.0 and self.val_ratio > 0.0 and self.test_ratio > 0.0):
            raise ValueError(
                "train_ratio, val_ratio, and test_ratio must all be > 0.0, got "
                f"({self.train_ratio}, {self.val_ratio}, {self.test_ratio})"
            )
        ratio_sum = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(ratio_sum - 1.0) > 1e-6:
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must sum to 1.0, got {ratio_sum}"
            )
        if self.num_bands < 1:
            raise ValueError(f"num_bands must be >= 1, got {self.num_bands}")
        if self.num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {self.num_classes}")
        if self.d_model < 1 or self.n_heads < 1 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be positive and divisible by "
                f"n_heads ({self.n_heads})"
            )
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0.0, got {self.learning_rate}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0.0, got {self.weight_decay}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")

    def expected_raw_files(self, base_dir: Path | None = None) -> tuple[Path, Path]:
        """Return expected Salinas raw .mat file paths."""
        if base_dir is None:
            return (self.salinas_cube_path, self.salinas_gt_path)
        return (base_dir / self.salinas_cube_path, base_dir / self.salinas_gt_path)

    def missing_raw_files(self, base_dir: Path | None = None) -> list[Path]:
        """Return any expected raw .mat paths that do not exist as files on disk."""
        return [path for path in self.expected_raw_files(base_dir) if not path.is_file()]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation of this config."""
        raw = asdict(self)
        return {k: str(v) if isinstance(v, Path) else v for k, v in raw.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SentinelFusion Gate 0 configuration.")
    parser.add_argument(
        "--verify-data",
        action="store_true",
        help="Exit non-zero if expected raw .mat files are missing.",
    )
    args = parser.parse_args(argv)

    cfg = Config()
    print(json.dumps(cfg.to_dict(), indent=2))

    missing = cfg.missing_raw_files()
    if missing:
        print("RAW_DATA_STATUS: MISSING", file=sys.stderr if args.verify_data else sys.stdout)
        for path in missing:
            print(f"MISSING: {path}", file=sys.stderr if args.verify_data else sys.stdout)
        return 1 if args.verify_data else 0

    print("RAW_DATA_STATUS: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
