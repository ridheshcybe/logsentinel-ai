"""Unit tests for sf.config."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from sf.config import Config


def test_default_config_values() -> None:
    cfg = Config()
    assert cfg.raw_data_dir == Path("sf/data/raw")
    assert cfg.salinas_cube_path == Path("sf/data/raw/Salinas_corrected.mat")
    assert cfg.salinas_gt_path == Path("sf/data/raw/Salinas_gt.mat")
    assert cfg.results_dir == Path("sf/results")
    assert cfg.seed == 42


def test_config_is_frozen() -> None:
    cfg = Config()
    with pytest.raises(FrozenInstanceError):
        cfg.seed = 99  # type: ignore[misc]


def test_invalid_split_ratios_raise() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        Config(train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)


def test_even_patch_size_raises() -> None:
    with pytest.raises(ValueError, match="positive odd integer"):
        Config(patch_size=4)


def test_indivisible_d_model_and_heads_raises() -> None:
    with pytest.raises(ValueError, match="divisible"):
        Config(d_model=65, n_heads=4)


def test_invalid_block_size_raises() -> None:
    with pytest.raises(ValueError, match="block_size"):
        Config(block_size=0)


def test_missing_raw_files_detection(tmp_path: Path) -> None:
    cfg = Config()
    raw_dir = tmp_path / "sf" / "data" / "raw"
    raw_dir.mkdir(parents=True)

    missing_both = cfg.missing_raw_files(base_dir=tmp_path)
    assert missing_both == [
        tmp_path / "sf/data/raw/Salinas_corrected.mat",
        tmp_path / "sf/data/raw/Salinas_gt.mat",
    ]

    cube_file = raw_dir / "Salinas_corrected.mat"
    cube_file.write_bytes(b"placeholder")
    missing_one = cfg.missing_raw_files(base_dir=tmp_path)
    assert missing_one == [tmp_path / "sf/data/raw/Salinas_gt.mat"]

    gt_file = raw_dir / "Salinas_gt.mat"
    gt_file.write_bytes(b"placeholder")
    assert cfg.missing_raw_files(base_dir=tmp_path) == []


def test_to_dict_is_json_serializable() -> None:
    cfg = Config()
    encoded = json.dumps(cfg.to_dict())
    decoded = json.loads(encoded)
    assert decoded["salinas_cube_path"] == "sf/data/raw/Salinas_corrected.mat"
    assert decoded["salinas_gt_path"] == "sf/data/raw/Salinas_gt.mat"
    assert decoded["seed"] == 42
