"""Sanity checks for SentinelFusion Gate 0: OVERFIT, SHUFFLE, and LEAKAGE."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn
from tqdm import tqdm

from sf.config import Config
from sf.data.salinas import load_salinas
from sf.data.splits import assert_valid_split, spatial_block_split
from sf.models.tiny_cnn import TinyCNN, set_seed


def _write_json(path: Path, payload: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _prepare_pca_splits(
    X: np.ndarray,
    y: np.ndarray,
    coords: np.ndarray,
    *,
    grid_shape: tuple[int, int] | None = None,
    block_size: int = 16,
    n_components: int = 30,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split spatially, fit StandardScaler and PCA on train only, and 0-index labels."""
    indices, _ = spatial_block_split(
        coords,
        grid_shape=grid_shape,
        block_size=block_size,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=seed,
    )
    train_idx = indices["train"]
    test_idx = indices["test"]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X[train_idx])
    X_test_scaled = scaler.transform(X[test_idx])

    pca = PCA(n_components=n_components, random_state=seed)
    X_train_pca = pca.fit_transform(X_train_scaled).astype(np.float32, copy=False)
    X_test_pca = pca.transform(X_test_scaled).astype(np.float32, copy=False)

    y_train = (y[train_idx] - 1).astype(np.int64, copy=False)
    y_test = (y[test_idx] - 1).astype(np.int64, copy=False)
    return X_train_pca, y_train, X_test_pca, y_test


def _train_tiny_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    num_classes: int = 16,
    steps: int = 300,
    lr: float = 1e-2,
    seed: int = 42,
    desc: str = "tiny_cnn",
) -> tuple[TinyCNN, float]:
    """Train TinyCNN with full-batch Adam for a fixed number of steps."""
    set_seed(seed)
    model = TinyCNN(input_dim=int(X_train.shape[1]), num_classes=num_classes, seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    x_t = torch.from_numpy(np.asarray(X_train, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(y_train, dtype=np.int64))

    model.train()
    pbar = tqdm(
        range(steps),
        desc=desc,
        file=sys.stderr,
        disable=not sys.stderr.isatty(),
    )
    for _ in pbar:
        optimizer.zero_grad()
        logits = model(x_t)
        loss = criterion(logits, y_t)
        loss.backward()
        optimizer.step()
        step_acc = float((logits.detach().argmax(dim=1) == y_t).float().mean().item())
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{step_acc:.4f}")

    model.eval()
    with torch.no_grad():
        preds = model(x_t).argmax(dim=1)
        train_acc = float((preds == y_t).float().mean().item())
    return model, train_acc


def run_overfit_check(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    num_classes: int = 16,
    n_samples: int = 200,
    steps: int = 300,
    lr: float = 1e-2,
    seed: int = 42,
    results_dir: Path = Path("results"),
) -> dict[str, object]:
    """Check that TinyCNN can overfit 200 train pixels in 300 steps (train acc > 0.95)."""
    rng = np.random.default_rng(seed)
    n = min(n_samples, len(X_train))
    chosen = rng.choice(len(X_train), size=n, replace=False)
    _, train_acc = _train_tiny_cnn(
        X_train[chosen],
        y_train[chosen],
        num_classes=num_classes,
        steps=steps,
        lr=lr,
        seed=seed,
        desc="overfit",
    )
    passed = train_acc > 0.95
    result: dict[str, object] = {
        "check": "overfit",
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "seed": seed,
        "n_samples": int(n),
        "steps": int(steps),
        "threshold": 0.95,
        "train_acc": train_acc,
    }
    _write_json(results_dir / "overfit.json", result)
    print(f"OVERFIT: {result['status']}")
    return result


def run_shuffle_check(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    num_classes: int = 16,
    steps: int = 100,
    lr: float = 1e-2,
    max_test_acc: float = 0.20,
    seed: int = 42,
    results_dir: Path = Path("results"),
) -> dict[str, object]:
    """Permute train labels and retrain; fail with LEAKAGE if test acc stays high."""
    rng = np.random.default_rng(seed + 1)
    y_train_shuffled = rng.permutation(y_train)
    model, train_acc = _train_tiny_cnn(
        X_train,
        y_train_shuffled,
        num_classes=num_classes,
        steps=steps,
        lr=lr,
        seed=seed,
        desc="shuffle",
    )

    model.eval()
    with torch.no_grad():
        x_test_t = torch.from_numpy(np.asarray(X_test, dtype=np.float32))
        y_test_t = torch.from_numpy(np.asarray(y_test, dtype=np.int64))
        test_preds = model(x_test_t).argmax(dim=1)
        test_acc = float((test_preds == y_test_t).float().mean().item())

    chance_acc = 1.0 / float(num_classes)
    passed = test_acc < max_test_acc
    result: dict[str, object] = {
        "check": "shuffle",
        "status": "PASS" if passed else "LEAKAGE",
        "passed": passed,
        "seed": seed,
        "steps": int(steps),
        "chance_acc": chance_acc,
        "max_test_acc": max_test_acc,
        "train_acc_shuffled": train_acc,
        "test_acc": test_acc,
    }
    _write_json(results_dir / "shuffle.json", result)
    print(f"SHUFFLE: {result['status']}")
    return result


def run_leakage_check(
    coords: np.ndarray,
    *,
    grid_shape: tuple[int, int] | None = None,
    block_size: int = 16,
    seed: int = 42,
    results_dir: Path = Path("results"),
) -> dict[str, object]:
    """Assert block disjointness and zero train/test 8-neighbour crossing."""
    with tqdm(
        total=2,
        desc="leakage",
        file=sys.stderr,
        disable=not sys.stderr.isatty(),
    ) as pbar:
        indices, split_grid = spatial_block_split(
            coords,
            grid_shape=grid_shape,
            block_size=block_size,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=seed,
        )
        pbar.update(1)
        assert_valid_split(split_grid)
        pbar.update(1)

    result: dict[str, object] = {
        "check": "leakage",
        "status": "PASS",
        "passed": True,
        "seed": seed,
        "block_size": int(block_size),
        "grid_shape": [int(split_grid.shape[0]), int(split_grid.shape[1])],
        "n_train": int(len(indices["train"])),
        "n_val": int(len(indices["val"])),
        "n_test": int(len(indices["test"])),
        "coordinate_overlap": False,
        "eight_neighbor_crossing": False,
    }
    _write_json(results_dir / "leakage.json", result)
    print(f"LEAKAGE: {result['status']}")
    return result


def main() -> int:
    cfg = Config()
    X, y, coords = load_salinas(cfg, drop_background=True)
    results_dir = Path("results")

    leakage_res = run_leakage_check(
        coords,
        block_size=cfg.block_size,
        seed=cfg.seed,
        results_dir=results_dir,
    )
    X_train_pca, y_train, X_test_pca, y_test = _prepare_pca_splits(
        X,
        y,
        coords,
        block_size=cfg.block_size,
        n_components=30,
        seed=cfg.seed,
    )
    overfit_res = run_overfit_check(
        X_train_pca,
        y_train,
        num_classes=cfg.num_classes,
        n_samples=200,
        steps=300,
        seed=cfg.seed,
        results_dir=results_dir,
    )
    shuffle_res = run_shuffle_check(
        X_train_pca,
        y_train,
        X_test_pca,
        y_test,
        num_classes=cfg.num_classes,
        steps=100,
        seed=cfg.seed,
        results_dir=results_dir,
    )

    for res in (overfit_res, shuffle_res, leakage_res):
        print(f"{res['check'].upper()}: {res['status']}")
    all_passed = bool(
        overfit_res["passed"] and shuffle_res["passed"] and leakage_res["passed"]
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
