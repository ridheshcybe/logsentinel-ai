"""RBF-SVM baseline on Salinas with train-only StandardScaler and PCA."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

from sf.config import Config
from sf.data.salinas import load_salinas
from sf.data.splits import spatial_block_split


def run_baseline(
    X: np.ndarray,
    y: np.ndarray,
    coords: np.ndarray,
    *,
    grid_shape: tuple[int, int] | None = None,
    block_size: int = 16,
    n_components: int = 30,
    seed: int = 42,
    output_path: Path | None = Path("results/baseline.json"),
) -> dict[str, object]:
    """Fit StandardScaler -> PCA -> SVC(rbf) on spatial-block train split and evaluate on test."""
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

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Fit scaler and PCA on TRAIN split only to prevent data leakage.
    with tqdm(
        total=3,
        desc="baseline PCA/SVM",
        file=sys.stderr,
        disable=not sys.stderr.isatty(),
    ) as pbar:
        pbar.set_postfix(stage="StandardScaler")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        pbar.update(1)

        pbar.set_postfix(stage=f"PCA({n_components})")
        pca = PCA(n_components=n_components, random_state=seed)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_test_pca = pca.transform(X_test_scaled)
        pbar.update(1)

        pbar.set_postfix(stage="SVC(rbf)")
        clf = SVC(kernel="rbf", random_state=seed)
        clf.fit(X_train_pca, y_train)

        y_train_pred = clf.predict(X_train_pca)
        y_test_pred = clf.predict(X_test_pca)
        train_oa_preview = float(accuracy_score(y_train, y_train_pred))
        pbar.set_postfix(stage="SVC(rbf)", train_oa=f"{train_oa_preview:.4f}")
        pbar.update(1)

    labels = sorted(set(np.unique(y).tolist()))
    train_oa = float(accuracy_score(y_train, y_train_pred))
    test_oa = float(accuracy_score(y_test, y_test_pred))
    test_macro_f1 = float(
        f1_score(y_test, y_test_pred, labels=labels, average="macro", zero_division=0)
    )
    cm = confusion_matrix(y_test, y_test_pred, labels=labels).tolist()

    results: dict[str, object] = {
        "seed": seed,
        "block_size": block_size,
        "n_components": n_components,
        "n_train": int(len(train_idx)),
        "n_val": int(len(indices["val"])),
        "n_test": int(len(test_idx)),
        "labels": [int(label) for label in labels],
        "train_oa": train_oa,
        "test_oa": test_oa,
        "test_macro_f1": test_macro_f1,
        "confusion_matrix": cm,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    return results


def main() -> int:
    cfg = Config()
    X, y, coords = load_salinas(cfg, drop_background=True)
    output_path = Path("results/baseline.json")
    run_baseline(
        X,
        y,
        coords,
        block_size=cfg.block_size,
        n_components=30,
        seed=cfg.seed,
        output_path=output_path,
    )

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    print(f"Saved metrics to {output_path}")
    print(f"train_oa={saved['train_oa']:.6f} | test_oa={saved['test_oa']:.6f}")
    print(f"test_macro_f1={saved['test_macro_f1']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
