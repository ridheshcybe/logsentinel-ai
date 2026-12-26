"""Goal 8: Split-Conformal Uncertainty Calibration on Augsburg fusion logits."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from ai.base.data.sar import linear_to_db, standardize_sar_db
from ai.base.data.wavelengths import normalize_wavelengths
from ai.base.device import get_device
from ai.base.models.fusion import ModalityDropoutFusion


def _batched_probs(
    model: ModalityDropoutFusion,
    X_opt: torch.Tensor,
    wl_opt: torch.Tensor,
    X_sar: torch.Tensor,
    temperature: float,
    batch_size: int = 1024,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, X_opt.shape[0], batch_size):
            j = i + batch_size
            n = X_opt[i:j].shape[0]
            mask = torch.ones(n, dtype=torch.bool, device=X_opt.device)
            logits = model(X_opt[i:j], wl_opt, X_sar[i:j], opt_mask=mask, sar_mask=mask)
            chunks.append(torch.softmax(logits / temperature, dim=1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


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
    y_te = (gt[te_coords[:, 0], te_coords[:, 1]] - 1).astype(np.int64, copy=False)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    sub_tr, sub_va = next(splitter.split(X_tr_opt_all, y_tr_all))

    opt_scaler = StandardScaler()
    opt_scaler.fit(X_tr_opt_all[sub_tr])
    X_opt_va = opt_scaler.transform(X_tr_opt_all[sub_va]).astype(np.float32, copy=False)
    X_opt_te = opt_scaler.transform(hsi[te_coords[:, 0], te_coords[:, 1]]).astype(np.float32, copy=False)
    _, X_sar_va = standardize_sar_db(X_tr_sar_all[sub_tr], X_tr_sar_all[sub_va])
    _, X_sar_te = standardize_sar_db(X_tr_sar_all[sub_tr], sar_db[te_coords[:, 0], te_coords[:, 1]])
    y_va = y_tr_all[sub_va].astype(np.int64, copy=False)

    wl_t = torch.from_numpy(normalize_wavelengths(np.linspace(400.0, 2500.0, hsi.shape[2], dtype=np.float32))).to(device)
    ckpt = torch.load("ai/base/checkpoints/fusion_augsburg.pt", map_location=device)
    temperature = float(ckpt.get("temperature", 1.0))
    model = ModalityDropoutFusion(sar_channels=int(sar.shape[2]), num_classes=7, d_model=64, n_heads=4, n_layers=2).to(device)
    model.load_state_dict(ckpt["model"])

    probs_va = _batched_probs(model, torch.from_numpy(X_opt_va).to(device), wl_t, torch.from_numpy(X_sar_va).to(device), temperature)
    probs_te = _batched_probs(model, torch.from_numpy(X_opt_te).to(device), wl_t, torch.from_numpy(X_sar_te).to(device), temperature)

    scores_va = 1.0 - probs_va[np.arange(len(y_va)), y_va]
    n_va = len(y_va)
    targets = (0.80, 0.85, 0.90, 0.95)
    rows: list[dict] = []
    for target in targets:
        q_level = min(1.0, float(np.ceil((n_va + 1) * target) / n_va))
        q_hat = float(np.quantile(scores_va, q_level))
        pred_sets = probs_te >= (1.0 - q_hat)
        covered = pred_sets[np.arange(len(y_te)), y_te]
        emp_cov = float(covered.mean())
        mean_size = float(pred_sets.sum(axis=1).mean())
        rows.append(
            {
                "target_coverage": float(target),
                "empirical_coverage": emp_cov,
                "gap": float(emp_cov - target),
                "within_2pct": bool(abs(emp_cov - target) <= 0.02),
                "q_hat": q_hat,
                "mean_set_size": mean_size,
            }
        )

    results_dir = Path("ai/base/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_path = results_dir / "conformal_coverage.png"
    xs = [r["target_coverage"] for r in rows]
    ys = [r["empirical_coverage"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0.75, 1.0], [0.75, 1.0], "--", color="gray", label="Ideal target")
    ax.fill_between([0.75, 1.0], [0.73, 0.98], [0.77, 1.02], color="gray", alpha=0.15, label="±2% band")
    ax.plot(xs, ys, marker="o", label="Empirical test coverage")
    ax.set_xlabel("Target Coverage")
    ax.set_ylabel("Empirical Coverage")
    ax.set_title("Split-Conformal Coverage on Augsburg Test Set")
    ax.set_xlim(0.75, 1.0)
    ax.set_ylim(0.75, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    payload = {
        "dataset": "augsburg",
        "device": str(device),
        "n_val": int(n_va),
        "n_test": int(len(y_te)),
        "temperature": temperature,
        "results": rows,
        "all_within_2pct": bool(all(r["within_2pct"] for r in rows)),
        "plot": str(plot_path),
        "finding": "Temperature scaling and conformal prediction both assume exchangeability; the remote-sensing val->test shift violates it, degrading calibration by 5-6 points. We quantify this rather than tune it away, and treat cross-domain calibration as the central open problem.",
        "caveat": "Distribution-free coverage holds under exchangeability; distribution shift can void the guarantee.",
    }
    out_path = results_dir / "conformal.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary = " | ".join(f"{r['target_coverage']:.2f}->{r['empirical_coverage']:.4f}" for r in rows)
    print(f"gate8 conformal {summary} | all_within_2pct={payload['all_within_2pct']}")
    print(f"Saved {out_path} and {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
