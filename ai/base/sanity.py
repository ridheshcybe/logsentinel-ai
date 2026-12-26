"""T4: Three Gate 0 sanity tests on real Salinas -> results/{overfit,shuffle,leakage}.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from ai.base.config import Config
from ai.base.data.salinas import load_salinas
from ai.base.data.splits import assert_valid_per_class_split, per_class_spatial_split
from ai.base.device import get_device
from ai.base.models.tiny_cnn import train_tiny_cnn


def _write_json(path: Path, payload: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def prepare_pca_splits(
    X: np.ndarray,
    y: np.ndarray,
    coords: np.ndarray,
    *,
    grid_shape: tuple[int, int] = (512, 217),
    train_ratio: float = 0.70,
    buffer_cols: int = 9,
    patch_size: int = 9,
    n_components: int = 30,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split per-class spatially, fit StandardScaler + PCA-30 on train only."""
    splits, _ = per_class_spatial_split(
        y,
        coords,
        grid_shape=grid_shape,
        train_ratio=train_ratio,
        buffer_cols=buffer_cols,
        patch_size=patch_size,
    )
    train_idx, test_idx = splits["train"], splits["test"]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X[train_idx])
    X_test_scaled = scaler.transform(X[test_idx])

    pca = PCA(n_components=n_components, random_state=seed)
    X_train_pca = pca.fit_transform(X_train_scaled).astype(np.float32, copy=False)
    X_test_pca = pca.transform(X_test_scaled).astype(np.float32, copy=False)

    y_train = (y[train_idx] - 1).astype(np.int64, copy=False)
    y_test = (y[test_idx] - 1).astype(np.int64, copy=False)
    return X_train_pca, y_train, X_test_pca, y_test


def run_overfit_check(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    num_classes: int = 16,
    n_samples: int = 200,
    steps: int = 300,
    lr: float = 1e-2,
    seed: int = 42,
    device: torch.device | None = None,
    results_dir: Path = Path("ai/base/results"),
) -> dict[str, object]:
    """1. OVERFIT: 200 train pixels, 300 steps, PASS if train acc > 0.95."""
    rng = np.random.default_rng(seed)
    n = min(n_samples, len(X_train))
    chosen = rng.choice(len(X_train), size=n, replace=False)
    _, train_acc = train_tiny_cnn(
        X_train[chosen],
        y_train[chosen],
        num_classes=num_classes,
        steps=steps,
        lr=lr,
        seed=seed,
        desc="overfit",
        device=device,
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
    print(f"OVERFIT: {result['status']} (train_acc={train_acc:.6f})")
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
    device: torch.device | None = None,
    results_dir: Path = Path("ai/base/results"),
) -> dict[str, object]:
    """2. SHUFFLE: permute train labels, retrain, PASS if test acc near 1/16."""
    dev = device if device is not None else get_device()
    rng = np.random.default_rng(seed + 1)
    y_train_shuffled = rng.permutation(y_train)
    model, train_acc = train_tiny_cnn(
        X_train,
        y_train_shuffled,
        num_classes=num_classes,
        steps=steps,
        lr=lr,
        seed=seed,
        desc="shuffle",
        device=dev,
    )
    model.eval()
    with torch.no_grad():
        x_test_t = torch.from_numpy(np.asarray(X_test, dtype=np.float32)).to(dev)
        y_test_t = torch.from_numpy(np.asarray(y_test, dtype=np.int64)).to(dev)
        test_preds = model(x_test_t).argmax(dim=1)
        test_acc = float((test_preds == y_test_t).float().mean().item())
        test_preds_np = test_preds.cpu().numpy()

    chance_acc = 1.0 / float(num_classes)
    majority_class_freq = float(np.bincount(y_test).max()) / float(len(y_test))
    test_macro_f1 = float(
        f1_score(
            y_test,
            test_preds_np,
            labels=list(range(num_classes)),
            average="macro",
            zero_division=0,
        )
    )
    passed = abs(test_acc - majority_class_freq) < 0.05 and test_macro_f1 < 0.15
    result: dict[str, object] = {
        "check": "shuffle",
        "status": "PASS" if passed else "LEAKAGE",
        "passed": passed,
        "seed": seed,
        "steps": int(steps),
        "chance_acc": chance_acc,
        "majority_class_freq": majority_class_freq,
        "test_macro_f1": test_macro_f1,
        "max_test_acc_delta": 0.05,
        "max_test_macro_f1": 0.15,
        "train_acc_shuffled": train_acc,
        "test_acc": test_acc,
    }
    _write_json(results_dir / "shuffle.json", result)
    print(
        f"SHUFFLE: {result['status']} "
        f"(test_acc={test_acc:.6f}, majority={majority_class_freq:.6f}, "
        f"macro_f1={test_macro_f1:.6f})"
    )
    return result


def run_leakage_check(
    y: np.ndarray,
    coords: np.ndarray,
    *,
    grid_shape: tuple[int, int] = (512, 217),
    train_ratio: float = 0.70,
    buffer_cols: int = 9,
    patch_size: int = 9,
    results_dir: Path = Path("ai/base/results"),
) -> dict[str, object]:
    """3. LEAKAGE: assert per-class split has zero shared 9x9 patch pixels."""
    with tqdm(
        total=2,
        desc="leakage",
        file=sys.stderr,
        disable=not sys.stderr.isatty(),
    ) as pbar:
        splits, split_grid = per_class_spatial_split(
            y,
            coords,
            grid_shape=grid_shape,
            train_ratio=train_ratio,
            buffer_cols=buffer_cols,
            patch_size=patch_size,
        )
        pbar.update(1)
        assert_valid_per_class_split(
            y, splits["train"], splits["test"], split_grid, patch_size=patch_size
        )
        pbar.update(1)

    result: dict[str, object] = {
        "check": "leakage",
        "status": "PASS",
        "passed": True,
        "buffer_cols": int(buffer_cols),
        "patch_size": int(patch_size),
        "n_train": int(len(splits["train"])),
        "n_test": int(len(splits["test"])),
        "shared_patch_pixels": 0,
        "classes_covered": 16,
    }
    _write_json(results_dir / "leakage.json", result)
    print(f"LEAKAGE: {result['status']} (shared_patch_pixels=0, classes=16/16)")
    return result


def main() -> int:
    cfg = Config()
    device = get_device()
    X, y, coords = load_salinas(cfg, drop_background=True)

    leakage = run_leakage_check(
        y,
        coords,
        grid_shape=(512, 217),
        train_ratio=cfg.train_ratio,
        buffer_cols=cfg.buffer_cols,
        patch_size=cfg.patch_size,
        results_dir=cfg.results_dir,
    )
    X_train_pca, y_train, X_test_pca, y_test = prepare_pca_splits(
        X,
        y,
        coords,
        grid_shape=(512, 217),
        train_ratio=cfg.train_ratio,
        buffer_cols=cfg.buffer_cols,
        patch_size=cfg.patch_size,
        n_components=30,
        seed=cfg.seed,
    )
    overfit = run_overfit_check(
        X_train_pca,
        y_train,
        num_classes=cfg.num_classes,
        n_samples=200,
        steps=300,
        seed=cfg.seed,
        device=device,
        results_dir=cfg.results_dir,
    )
    shuffle = run_shuffle_check(
        X_train_pca,
        y_train,
        X_test_pca,
        y_test,
        num_classes=cfg.num_classes,
        steps=100,
        seed=cfg.seed,
        device=device,
        results_dir=cfg.results_dir,
    )

    all_passed = bool(overfit["passed"] and shuffle["passed"] and leakage["passed"])
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
