"""Goal 4: Uncertainty & Calibration — reliability diagrams, ECE, and per-modality attribution."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from ai.base.calibration import TemperatureScaler, expected_calibration_error
from ai.base.data.sar import linear_to_db, standardize_sar_db
from ai.base.data.wavelengths import normalize_wavelengths
from ai.base.device import get_device
from ai.base.models.fusion import ModalityDropoutFusion


def _batched_logits(
    model: ModalityDropoutFusion,
    X_opt: torch.Tensor,
    wl_opt: torch.Tensor,
    X_sar: torch.Tensor,
    opt_mask: torch.Tensor,
    sar_mask: torch.Tensor,
    *,
    batch_size: int = 1024,
) -> torch.Tensor:
    model.eval()
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, X_opt.shape[0], batch_size):
            j = i + batch_size
            chunks.append(
                model(
                    X_opt[i:j],
                    wl_opt,
                    X_sar[i:j],
                    opt_mask=opt_mask[i:j],
                    sar_mask=sar_mask[i:j],
                ).cpu()
            )
    return torch.cat(chunks, dim=0)


def _reliability_bins(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    n_bins: int = 15,
) -> dict[str, list[float | int | None]]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    confidences = p.max(axis=1)
    predictions = p.argmax(axis=1)
    accuracies = (predictions == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_acc: list[float | None] = []
    bin_conf: list[float | None] = []
    bin_count: list[int] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (
            (confidences > lo) & (confidences <= hi)
            if lo > 0.0
            else (confidences >= lo) & (confidences <= hi)
        )
        cnt = int(in_bin.sum())
        bin_count.append(cnt)
        if cnt > 0:
            bin_acc.append(float(accuracies[in_bin].mean()))
            bin_conf.append(float(confidences[in_bin].mean()))
        else:
            bin_acc.append(None)
            bin_conf.append(None)
    return {
        "bin_edges": [float(e) for e in edges],
        "bin_acc": bin_acc,
        "bin_conf": bin_conf,
        "bin_count": bin_count,
    }


def _attribution_metrics(
    logits: torch.Tensor,
    temperature: float,
    y_true: np.ndarray,
    *,
    num_classes: int = 7,
) -> dict[str, float]:
    probs = torch.softmax(logits / temperature, dim=1).numpy()
    preds = probs.argmax(axis=1)
    return {
        "oa": float(accuracy_score(y_true, preds)),
        "macro_f1": float(
            f1_score(y_true, preds, labels=list(range(num_classes)), average="macro", zero_division=0)
        ),
        "mean_confidence": float(probs.max(axis=1).mean()),
    }


def main() -> int:
    seed = 42
    device = get_device()

    data_dir = Path("ai/base/data/raw/augsburg/Augsburg")
    hsi = np.asarray(sio.loadmat(data_dir / "augsburg_hsi.mat")["augsburg_hsi"], dtype=np.float32)
    sar = np.asarray(sio.loadmat(data_dir / "augsburg_sar.mat")["augsburg_sar"], dtype=np.float32)
    gt = np.asarray(sio.loadmat(data_dir / "augsburg_gt.mat")["augsburg_gt"], dtype=np.int64)
    idx_mat = sio.loadmat(data_dir / "augsburg_index.mat")
    tr_coords = np.asarray(idx_mat["augsburg_train"], dtype=np.int64)
    te_coords = np.asarray(idx_mat["augsburg_test"], dtype=np.int64)

    sar_db = linear_to_db(np.abs(sar), eps=1e-6, clip_min=-30.0, clip_max=35.0)
    X_tr_opt_all = hsi[tr_coords[:, 0], tr_coords[:, 1]]
    X_tr_sar_all = sar_db[tr_coords[:, 0], tr_coords[:, 1]]
    y_tr_all = gt[tr_coords[:, 0], tr_coords[:, 1]] - 1

    X_te_opt = hsi[te_coords[:, 0], te_coords[:, 1]]
    X_te_sar = sar_db[te_coords[:, 0], te_coords[:, 1]]
    y_te = (gt[te_coords[:, 0], te_coords[:, 1]] - 1).astype(np.int64, copy=False)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    sub_tr, sub_va = next(splitter.split(X_tr_opt_all, y_tr_all))

    opt_scaler = StandardScaler()
    opt_scaler.fit(X_tr_opt_all[sub_tr])
    X_opt_va = opt_scaler.transform(X_tr_opt_all[sub_va]).astype(np.float32, copy=False)
    X_opt_te = opt_scaler.transform(X_te_opt).astype(np.float32, copy=False)
    _, X_sar_va = standardize_sar_db(X_tr_sar_all[sub_tr], X_tr_sar_all[sub_va])
    _, X_sar_te = standardize_sar_db(X_tr_sar_all[sub_tr], X_te_sar)
    y_va = y_tr_all[sub_va].astype(np.int64, copy=False)

    wl_np = normalize_wavelengths(np.linspace(400.0, 2500.0, hsi.shape[2], dtype=np.float32))
    wl_t = torch.from_numpy(wl_np).to(device)
    X_opt_va_t = torch.from_numpy(X_opt_va).to(device)
    X_sar_va_t = torch.from_numpy(X_sar_va).to(device)
    X_opt_te_t = torch.from_numpy(X_opt_te).to(device)
    X_sar_te_t = torch.from_numpy(X_sar_te).to(device)

    ckpt_path = Path("ai/base/checkpoints/fusion_augsburg.pt")
    ckpt = torch.load(ckpt_path, map_location=device)
    model = ModalityDropoutFusion(
        sar_channels=int(sar.shape[2]),
        num_classes=7,
        d_model=64,
        n_heads=4,
        n_layers=2,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    n_va = len(y_va)
    n_te = len(y_te)
    va_logits = _batched_logits(
        model,
        X_opt_va_t,
        wl_t,
        X_sar_va_t,
        torch.ones(n_va, dtype=torch.bool, device=device),
        torch.ones(n_va, dtype=torch.bool, device=device),
    )
    if "temperature" in ckpt:
        temperature = float(ckpt["temperature"])
    else:
        scaler = TemperatureScaler()
        scaler.fit(va_logits, torch.from_numpy(y_va))
        temperature = float(scaler.temperature.item())

    ones_te = torch.ones(n_te, dtype=torch.bool, device=device)
    zeros_te = torch.zeros(n_te, dtype=torch.bool, device=device)

    logits_fusion = _batched_logits(model, X_opt_te_t, wl_t, X_sar_te_t, ones_te, ones_te)
    logits_opt = _batched_logits(model, X_opt_te_t, wl_t, X_sar_te_t, ones_te, zeros_te)
    logits_sar = _batched_logits(model, X_opt_te_t, wl_t, X_sar_te_t, zeros_te, ones_te)

    probs_before = torch.softmax(logits_fusion, dim=1).numpy()
    probs_after = torch.softmax(logits_fusion / temperature, dim=1).numpy()

    ece_before = expected_calibration_error(probs_before, y_te, n_bins=15)
    ece_after = expected_calibration_error(probs_after, y_te, n_bins=15)
    bins_before = _reliability_bins(probs_before, y_te, n_bins=15)
    bins_after = _reliability_bins(probs_after, y_te, n_bins=15)

    attribution = {
        "fusion": _attribution_metrics(logits_fusion, temperature, y_te),
        "optical_only": _attribution_metrics(logits_opt, temperature, y_te),
        "sar_only": _attribution_metrics(logits_sar, temperature, y_te),
    }

    results_dir = Path("ai/base/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_path = results_dir / "reliability_diagram.png"

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", label="Perfect calibration")
    xs_b = [c for c, a in zip(bins_before["bin_conf"], bins_before["bin_acc"]) if c is not None and a is not None]
    ys_b = [a for c, a in zip(bins_before["bin_conf"], bins_before["bin_acc"]) if c is not None and a is not None]
    xs_a = [c for c, a in zip(bins_after["bin_conf"], bins_after["bin_acc"]) if c is not None and a is not None]
    ys_a = [a for c, a in zip(bins_after["bin_conf"], bins_after["bin_acc"]) if c is not None and a is not None]
    ax.plot(xs_b, ys_b, marker="o", label=f"Before scaling (ECE={ece_before:.4f})")
    ax.plot(xs_a, ys_a, marker="s", label=f"After T={temperature:.3f} (ECE={ece_after:.4f})")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("Augsburg Fusion Reliability Diagram (15 bins)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    payload = {
        "dataset": "augsburg",
        "device": str(device),
        "seed": seed,
        "n_val": int(n_va),
        "n_test": int(n_te),
        "n_bins": 15,
        "temperature": temperature,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "reliability_before": bins_before,
        "reliability_after": bins_after,
        "per_modality_attribution": attribution,
        "plot": str(plot_path),
        "checkpoint": str(ckpt_path),
    }
    out_path = results_dir / "calibration.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"gate4 T={temperature:.4f} | ece_before={ece_before:.6f} | ece_after={ece_after:.6f} "
        f"| fusion_oa={attribution['fusion']['oa']:.4f} | opt_oa={attribution['optical_only']['oa']:.4f} "
        f"| sar_oa={attribution['sar_only']['oa']:.4f}"
    )
    print(f"Saved {out_path} and {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
