"""Unit tests for sf.models.tiny_cnn and sf.sanity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sf.models.tiny_cnn import TinyCNN
from sf.sanity import (
    _prepare_pca_splits,
    run_leakage_check,
    run_overfit_check,
    run_shuffle_check,
)


def test_tiny_cnn_architecture_and_determinism() -> None:
    m1 = TinyCNN(input_dim=30, num_classes=16, seed=42)
    m2 = TinyCNN(input_dim=30, num_classes=16, seed=42)

    conv_layers = [m for m in m1.modules() if isinstance(m, nn.Conv1d)]
    dropout_layers = [m for m in m1.modules() if isinstance(m, nn.Dropout)]
    assert len(conv_layers) == 3
    assert len(dropout_layers) == 0

    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)

    out = m1(torch.zeros((8, 30), dtype=torch.float32))
    assert tuple(out.shape) == (8, 16)


def test_sanity_overfit_shuffle_leakage_on_synthetic(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    height, width, bands, num_classes = 64, 64, 204, 16
    coords = np.indices((height, width), dtype=np.int64).reshape(2, -1).T
    y = rng.integers(1, num_classes + 1, size=height * width, dtype=np.int64)
    centers = rng.normal(0.0, 2.0, size=(num_classes, bands)).astype(np.float32)
    X = centers[y - 1] + rng.normal(0.0, 0.5, size=(height * width, bands)).astype(
        np.float32
    )

    leakage = run_leakage_check(
        coords,
        grid_shape=(height, width),
        block_size=16,
        seed=42,
        results_dir=tmp_path,
    )
    assert leakage["passed"] is True
    assert json.loads((tmp_path / "leakage.json").read_text()) == leakage

    X_train_pca, y_train, X_test_pca, y_test = _prepare_pca_splits(
        X,
        y,
        coords,
        grid_shape=(height, width),
        block_size=16,
        n_components=30,
        seed=42,
    )

    overfit = run_overfit_check(
        X_train_pca,
        y_train,
        num_classes=num_classes,
        n_samples=200,
        steps=300,
        seed=42,
        results_dir=tmp_path,
    )
    assert overfit["passed"] is True
    assert overfit["train_acc"] > 0.95
    assert json.loads((tmp_path / "overfit.json").read_text()) == overfit

    shuffle = run_shuffle_check(
        X_train_pca,
        y_train,
        X_test_pca,
        y_test,
        num_classes=num_classes,
        steps=50,
        seed=42,
        results_dir=tmp_path,
    )
    assert shuffle["passed"] is True
    assert json.loads((tmp_path / "shuffle.json").read_text()) == shuffle
