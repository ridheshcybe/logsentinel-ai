"""T5: End-to-end Gate 0 runner (T1 -> T4 -> gate0.json) on real Salinas data."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ai.base.baseline import run_baseline
from ai.base.config import Config
from ai.base.data.salinas import load_salinas
from ai.base.data.splits import per_class_spatial_split, save_salinas_split_map
from ai.base.device import get_device
from ai.base.models.tiny_cnn import save_checkpoint, train_tiny_cnn
from ai.base.sanity import (
    prepare_pca_splits,
    run_leakage_check,
    run_overfit_check,
    run_shuffle_check,
)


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
        "check       | status | evidence",
        "------------+--------+--------------------------------------------------------",
        f"overfit     | {'PASS' if overfit['passed'] else 'FAIL':<6} | train_acc={ov_ev['train_acc']:.6f} (thr>{ov_ev['threshold']})",
        f"shuffle     | {'PASS' if shuffle['passed'] else 'FAIL':<6} | test_acc={sh_ev['test_acc']:.6f}, majority={sh_ev['majority_class_freq']:.6f}, macro_f1={sh_ev['test_macro_f1']:.6f}",
        f"leakage     | {'PASS' if leakage['passed'] else 'FAIL':<6} | shared_patch_pixels={lk_ev['shared_patch_pixels']}, classes={lk_ev['classes_covered']}/16",
        "------------+--------+--------------------------------------------------------",
        f"baseline_oa |        | {float(gate0['baseline_oa']):.6f}",
        f"cnn_oa      |        | {float(gate0['cnn_oa']):.6f}",
        "------------+--------+--------------------------------------------------------",
        verdict,
    ]
    return "\n".join(lines)


def main() -> int:
    cfg = Config()
    device = get_device()
    results_dir = cfg.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    with tqdm(
        total=5,
        desc="1/5 split",
        file=sys.stderr,
        disable=not sys.stderr.isatty(),
    ) as outer:
        # 1/5 Split
        X, y, coords = load_salinas(cfg, drop_background=True)
        _, split_grid = per_class_spatial_split(
            y,
            coords,
            grid_shape=(512, 217),
            train_ratio=cfg.train_ratio,
            buffer_cols=cfg.buffer_cols,
            patch_size=cfg.patch_size,
        )
        save_salinas_split_map(split_grid, results_dir / "salinas_split.png")
        outer.update(1)

        # 2/5 Baseline
        outer.set_description("2/5 baseline")
        baseline_res = run_baseline(
            X,
            y,
            coords,
            grid_shape=(512, 217),
            train_ratio=cfg.train_ratio,
            buffer_cols=cfg.buffer_cols,
            patch_size=cfg.patch_size,
            n_components=30,
            seed=cfg.seed,
            output_path=results_dir / "baseline.json",
        )
        outer.update(1)

        # 3/5 Sanity
        outer.set_description("3/5 sanity")
        leakage_res = run_leakage_check(
            y,
            coords,
            grid_shape=(512, 217),
            train_ratio=cfg.train_ratio,
            buffer_cols=cfg.buffer_cols,
            patch_size=cfg.patch_size,
            results_dir=results_dir,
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
        overfit_res = run_overfit_check(
            X_train_pca,
            y_train,
            num_classes=cfg.num_classes,
            n_samples=200,
            steps=300,
            seed=cfg.seed,
            device=device,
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
            device=device,
            results_dir=results_dir,
        )
        outer.update(1)

        # 4/5 TinyCNN
        outer.set_description("4/5 cnn")
        model, _ = train_tiny_cnn(
            X_train_pca,
            y_train,
            num_classes=cfg.num_classes,
            steps=100,
            lr=1e-2,
            seed=cfg.seed,
            desc="tiny_cnn",
            device=device,
        )
        save_checkpoint(model, cfg.checkpoints_dir / "tiny_cnn.pt")
        model.eval()
        with torch.no_grad():
            x_test_t = torch.from_numpy(np.asarray(X_test_pca, dtype=np.float32)).to(device)
            y_test_t = torch.from_numpy(np.asarray(y_test, dtype=np.int64)).to(device)
            cnn_oa = float((model(x_test_t).argmax(dim=1) == y_test_t).float().mean().item())
        outer.update(1)

        # 5/5 Report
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
        gate0_path = results_dir / "gate0.json"
        gate0_path.write_text(json.dumps(gate0, indent=2) + "\n", encoding="utf-8")
        outer.update(1)

    saved = json.loads(gate0_path.read_text(encoding="utf-8"))
    print(format_gate0_table(saved))
    return 0 if saved["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
