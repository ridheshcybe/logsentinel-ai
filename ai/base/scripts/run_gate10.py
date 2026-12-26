"""Goal 10: Explainability Attribution — per-modality occlusion attribution + stability check."""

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


def _modality_drops(
    model: ModalityDropoutFusion,
    x_opt: torch.Tensor,
    wl_t: torch.Tensor,
    x_sar: torch.Tensor,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = x_opt.shape[0]
    ones = torch.ones(n, dtype=torch.bool, device=x_opt.device)
    zeros = torch.zeros(n, dtype=torch.bool, device=x_opt.device)
    with torch.no_grad():
        p_full = torch.softmax(model(x_opt, wl_t, x_sar, opt_mask=ones, sar_mask=ones) / temperature, dim=1)
        pred_cls = p_full.argmax(dim=1)
        base_p = p_full[torch.arange(n, device=x_opt.device), pred_cls]

        p_no_opt = torch.softmax(model(x_opt, wl_t, x_sar, opt_mask=zeros, sar_mask=ones) / temperature, dim=1)
        p_no_sar = torch.softmax(model(x_opt, wl_t, x_sar, opt_mask=ones, sar_mask=zeros) / temperature, dim=1)

        opt_attr = (base_p - p_no_opt[torch.arange(n, device=x_opt.device), pred_cls]).cpu().numpy()
        sar_attr = (base_p - p_no_sar[torch.arange(n, device=x_opt.device), pred_cls]).cpu().numpy()
    return opt_attr, sar_attr


def main() -> int:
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

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    sub_tr, _ = next(splitter.split(X_tr_opt_all, y_tr_all))
    opt_scaler = StandardScaler()
    opt_scaler.fit(X_tr_opt_all[sub_tr])
    X_opt_te = opt_scaler.transform(hsi[te_coords[:, 0], te_coords[:, 1]]).astype(np.float32, copy=False)
    _, X_sar_te = standardize_sar_db(X_tr_sar_all[sub_tr], sar_db[te_coords[:, 0], te_coords[:, 1]])
    wl_t = torch.from_numpy(normalize_wavelengths(np.linspace(400.0, 2500.0, hsi.shape[2], dtype=np.float32))).to(device)

    ckpt = torch.load("ai/base/checkpoints/fusion_augsburg.pt", map_location=device)
    temperature = float(ckpt.get("temperature", 1.0))
    model = ModalityDropoutFusion(sar_channels=int(sar.shape[2]), num_classes=7, d_model=64, n_heads=4, n_layers=2).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_opt_te), size=min(256, len(X_opt_te)), replace=False)
    xo_base = torch.from_numpy(X_opt_te[sample_idx]).to(device)
    xs_base = torch.from_numpy(X_sar_te[sample_idx]).to(device)

    opt_clean, sar_clean = _modality_drops(model, xo_base, wl_t, xs_base, temperature)

    # Shortcut check: confirm SAR dominance is not an artifact of static input scaling
    n_s = xo_base.shape[0]
    ones_s = torch.ones(n_s, dtype=torch.bool, device=device)
    zeros_s = torch.zeros(n_s, dtype=torch.bool, device=device)
    with torch.no_grad():
        p_sar_off = torch.softmax(model(xo_base, wl_t, xs_base, opt_mask=ones_s, sar_mask=zeros_s) / temperature, dim=1)
        pred_cls_s = p_sar_off.argmax(dim=1)
        p_both_off = torch.softmax(model(xo_base, wl_t, xs_base, opt_mask=zeros_s, sar_mask=zeros_s) / temperature, dim=1)
        opt_attr_sar_ablated = float(
            (p_sar_off[torch.arange(n_s, device=device), pred_cls_s] - p_both_off[torch.arange(n_s, device=device), pred_cls_s]).mean().item()
        )
    sar_ablation_check = {
        "optical_attr_with_sar": float(opt_clean.mean()),
        "optical_attr_sar_ablated": opt_attr_sar_ablated,
        "attribution_shifts": bool(abs(opt_attr_sar_ablated - float(opt_clean.mean())) > 0.01),
    }

    # Stability across 3 small Gaussian noise seeds
    corrs: list[float] = []
    for s in (101, 102, 103):
        g = torch.Generator(device="cpu").manual_seed(s)
        n_opt = torch.randn(xo_base.shape, generator=g).to(device) * 0.02
        n_sar = torch.randn(xs_base.shape, generator=g).to(device) * 0.02
        oa, sa = _modality_drops(model, xo_base + n_opt, wl_t, xs_base + n_sar, temperature)
        corrs.append(float(np.corrcoef(opt_clean, oa)[0, 1]))
        corrs.append(float(np.corrcoef(sar_clean, sa)[0, 1]))
    mean_corr = float(np.mean(corrs))

    results_dir = Path("ai/base/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_path = results_dir / "attribution_overlay.png"
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Optical (HSI)", "SAR (dB)"], [float(opt_clean.mean()), float(sar_clean.mean())], color=["#2b6cb0", "#c05621"])
    ax.set_ylabel("Mean Probability Drop on Occlusion")
    ax.set_title("Per-Modality Attention (suggestive, not causal)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    payload = {
        "dataset": "augsburg",
        "n_samples": int(len(sample_idx)),
        "label": "attention",
        "mean_optical_attribution": float(opt_clean.mean()),
        "mean_sar_attribution": float(sar_clean.mean()),
        "cross_seed_stability_corr": mean_corr,
        "sar_ablation_check": sar_ablation_check,
        "passed": bool(mean_corr > 0.8),
        "plot": str(plot_path),
        "caveat": "Saliency/attribution is suggestive attention, not causal evidence.",
    }
    out_path = results_dir / "attribution.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"gate10 opt={payload['mean_optical_attribution']:.4f} | sar={payload['mean_sar_attribution']:.4f} "
        f"| stability_corr={mean_corr:.4f} | passed={payload['passed']}"
    )
    print(f"Saved {out_path} and {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
