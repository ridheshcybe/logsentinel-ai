"""End-to-end Gate 0 runner: loader -> split -> baseline -> sanity -> gate0.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from sf.baseline import run_baseline
from sf.config import Config
from sf.data.salinas import load_salinas
from sf.data.splits import save_split_map, spatial_block_split
from sf.sanity import (
    _prepare_pca_splits,
    _train_tiny_cnn,
    run_leakage_check,
    run_overfit_check,
    run_shuffle_check,
)


def run_gate0(
    X: np.ndarray,
    y: np.ndarray,
    coords: np.ndarray,
    *,
    grid_shape: tuple[int, int] | None = None,
    block_size: int = 16,
    num_classes: int = 16,
    seed: int = 42,
    overfit_steps: int = 300,
    shuffle_steps: int = 100,
    cnn_steps: int = 100,
    results_dir: Path = Path("results"),
) -> dict[str, object]:
    """Run split, baseline, sanity checks, and TinyCNN test OA; write gate0.json."""
    results_dir.mkdir(parents=True, exist_ok=True)

    with tqdm(
        total=5,
        desc="1/5 split",
        file=sys.stderr,
        disable=not sys.stderr.isatty(),
    ) as outer:
        # 1. Split
        _, split_grid = spatial_block_split(
            coords,
            grid_shape=grid_shape,
            block_size=block_size,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=seed,
        )
        save_split_map(split_grid, results_dir / "split_map.png")
        outer.update(1)

        # 2. Baseline (SVC rbf on train-only StandardScaler + PCA-30)
        outer.set_description("2/5 baseline")
        baseline_res = run_baseline(
            X,
            y,
            coords,
            grid_shape=grid_shape,
            block_size=block_size,
            n_components=30,
            seed=seed,
            output_path=results_dir / "baseline.json",
        )
        outer.update(1)

        # 3. Sanity checks
        outer.set_description("3/5 sanity")
        leakage_res = run_leakage_check(
            coords,
            grid_shape=grid_shape,
            block_size=block_size,
            seed=seed,
            results_dir=results_dir,
        )
        X_train_pca, y_train, X_test_pca, y_test = _prepare_pca_splits(
            X,
            y,
            coords,
            grid_shape=grid_shape,
            block_size=block_size,
            n_components=30,
            seed=seed,
        )
        overfit_res = run_overfit_check(
            X_train_pca,
            y_train,
            num_classes=num_classes,
            n_samples=200,
            steps=overfit_steps,
            seed=seed,
            results_dir=results_dir,
        )
        shuffle_res = run_shuffle_check(
            X_train_pca,
            y_train,
            X_test_pca,
            y_test,
            num_classes=num_classes,
            steps=shuffle_steps,
            seed=seed,
            results_dir=results_dir,
        )
        outer.update(1)

        # 4. TinyCNN test OA on unshuffled train labels
        outer.set_description("4/5 cnn")
        model, _ = _train_tiny_cnn(
            X_train_pca,
            y_train,
            num_classes=num_classes,
            steps=cnn_steps,
            seed=seed,
            desc="tiny_cnn",
        )
        model.eval()
        with torch.no_grad():
            x_test_t = torch.from_numpy(np.asarray(X_test_pca, dtype=np.float32))
            y_test_t = torch.from_numpy(np.asarray(y_test, dtype=np.int64))
            cnn_oa = float((model(x_test_t).argmax(dim=1) == y_test_t).float().mean().item())
        outer.update(1)

        # 5. Report
        outer.set_description("5/5 report")
        all_passed = bool(
            overfit_res["passed"] and shuffle_res["passed"] and leakage_res["passed"]
        )
        gate0: dict[str, object] = {
            "overfit": {"passed": bool(overfit_res["passed"]), "evidence": overfit_res},
            "shuffle": {"passed": bool(shuffle_res["passed"]), "evidence": shuffle_res},
            "leakage": {"passed": bool(leakage_res["passed"]), "evidence": leakage_res},
            "baseline_oa": float(baseline_res["test_oa"]),
            "cnn_oa": cnn_oa,
            "all_passed": all_passed,
        }
        out_path = results_dir / "gate0.json"
        out_path.write_text(json.dumps(gate0, indent=2) + "\n", encoding="utf-8")
        outer.update(1)
    return gate0


def format_gate0_table(gate0: dict[str, object]) -> str:
    """Format final Gate 0 summary table with raw numbers."""
    overfit = gate0["overfit"]
    shuffle = gate0["shuffle"]
    leakage = gate0["leakage"]
    assert isinstance(overfit, dict) and isinstance(shuffle, dict) and isinstance(leakage, dict)

    ov_ev = overfit["evidence"]
    sh_ev = shuffle["evidence"]
    lk_ev = leakage["evidence"]

    verdict = "GATE 0: PASSED" if gate0["all_passed"] else "GATE 0: FAILED"
    lines = [
        "check      | status | evidence",
        "-----------+--------+----------------------------------------",
        f"overfit    | {'PASS' if overfit['passed'] else 'FAIL':<6} | train_acc={ov_ev['train_acc']:.6f} (thr>{ov_ev['threshold']})",
        f"shuffle    | {'PASS' if shuffle['passed'] else 'FAIL':<6} | test_acc={sh_ev['test_acc']:.6f} (max<{sh_ev['max_test_acc']})",
        f"leakage    | {'PASS' if leakage['passed'] else 'FAIL':<6} | overlap={lk_ev['coordinate_overlap']}, 8nbr={lk_ev['eight_neighbor_crossing']}",
        "-----------+--------+----------------------------------------",
        f"baseline_oa|        | {float(gate0['baseline_oa']):.6f}",
        f"cnn_oa     |        | {float(gate0['cnn_oa']):.6f}",
        "-----------+--------+----------------------------------------",
        verdict,
    ]
    return "\n".join(lines)


def main() -> int:
    cfg = Config()
    results_dir = Path("results")
    X, y, coords = load_salinas(cfg, drop_background=True)
    run_gate0(
        X,
        y,
        coords,
        block_size=cfg.block_size,
        num_classes=cfg.num_classes,
        seed=cfg.seed,
        results_dir=results_dir,
    )
    saved = json.loads((results_dir / "gate0.json").read_text(encoding="utf-8"))
    print(format_gate0_table(saved))
    return 0 if saved["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
