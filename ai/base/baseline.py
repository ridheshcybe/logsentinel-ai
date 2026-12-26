"""T2: RBF-SVM baseline on Salinas with train-only StandardScaler and PCA-30."""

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

from ai.base.config import Config
from ai.base.data.salinas import load_salinas
from ai.base.data.splits import per_class_spatial_split


def run_baseline(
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
    output_path: Path = Path("ai/base/results/baseline.json"),
) -> dict[str, object]:
    """Fit StandardScaler -> PCA-30 -> SVC(rbf) on per-class spatial split."""
    splits, _ = per_class_spatial_split(
        y,
        coords,
        grid_shape=grid_shape,
        train_ratio=train_ratio,
        buffer_cols=buffer_cols,
        patch_size=patch_size,
    )
    train_idx = splits["train"]
    test_idx = splits["test"]

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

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
        train_oa = float(accuracy_score(y_train, y_train_pred))
        pbar.set_postfix(stage="SVC(rbf)", train_oa=f"{train_oa:.4f}")
        pbar.update(1)

    labels = list(range(1, 17))
    test_oa = float(accuracy_score(y_test, y_test_pred))
    test_macro_f1 = float(
        f1_score(y_test, y_test_pred, labels=labels, average="macro", zero_division=0)
    )
    cm = confusion_matrix(y_test, y_test_pred, labels=labels).tolist()

    results: dict[str, object] = {
        "seed": seed,
        "n_components": n_components,
        "buffer_cols": buffer_cols,
        "patch_size": patch_size,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "labels": labels,
        "train_oa": train_oa,
        "test_oa": test_oa,
        "test_macro_f1": test_macro_f1,
        "confusion_matrix": cm,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def main() -> int:
    cfg = Config()
    X, y, coords = load_salinas(cfg, drop_background=True)
    out_path = cfg.results_dir / "baseline.json"
    run_baseline(
        X,
        y,
        coords,
        grid_shape=(512, 217),
        train_ratio=cfg.train_ratio,
        buffer_cols=cfg.buffer_cols,
        patch_size=cfg.patch_size,
        n_components=30,
        seed=cfg.seed,
        output_path=out_path,
    )
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    print(f"Saved metrics to {out_path}")
    print(f"train_oa={saved['train_oa']:.6f} | test_oa={saved['test_oa']:.6f}")
    print(f"test_macro_f1={saved['test_macro_f1']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
