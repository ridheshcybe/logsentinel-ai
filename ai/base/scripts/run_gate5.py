"""Goal 5: Temporal Change Detection on real Pune Sentinel-2 L2A with injected synthetic change."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch

from ai.base.data.wavelengths import normalize_wavelengths
from ai.base.device import get_device
from ai.base.models.spectral_vit import SpectralViT

S2_WAVELENGTHS_NM = np.array([490.0, 560.0, 665.0, 842.0], dtype=np.float32)


def _fft_shift(ref: np.ndarray, mov: np.ndarray) -> tuple[float, float, float]:
    r = ref - ref.mean()
    m = mov - mov.mean()
    f_r = np.fft.fft2(r)
    f_m = np.fft.fft2(m)
    cc = np.fft.ifft2(f_r * np.conj(f_m) / (np.abs(f_r * np.conj(f_m)) + 1e-8)).real
    idx = np.unravel_index(np.argmax(cc), cc.shape)
    dy = float(idx[0] if idx[0] < ref.shape[0] // 2 else idx[0] - ref.shape[0])
    dx = float(idx[1] if idx[1] < ref.shape[1] // 2 else idx[1] - ref.shape[1])
    return dy, dx, float(np.hypot(dy, dx))


def _rgb_preview(cube: np.ndarray) -> np.ndarray:
    # cube shape: (H, W, 4) ordered B02, B03, B04, B08
    rgb = cube[..., [2, 1, 0]].astype(np.float32)
    lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def main() -> int:
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()

    aoi_id = "pune_khadakwasla"
    tif_path = Path("ai/base/data/raw/pune") / aoi_id / "s2_l2a.tif"
    with rasterio.open(tif_path) as src:
        raw = src.read().astype(np.float32)  # (C, H, W)
    cube = np.transpose(raw[:4], (1, 2, 0))  # (H, W, 4)

    # Downsample to 64x64 for fast on-device embedding
    h_idx = np.linspace(0, cube.shape[0] - 1, 64).astype(int)
    w_idx = np.linspace(0, cube.shape[1] - 1, 64).astype(int)
    before = cube[np.ix_(h_idx, w_idx)].copy()
    after = before.copy()

    # Inject 2 localized synthetic change patches for measurable recall
    gt_mask = np.zeros((64, 64), dtype=bool)
    gt_mask[10:22, 12:24] = True
    gt_mask[40:52, 38:50] = True
    after[gt_mask] = after[gt_mask] * 1.85 + 0.15 * np.max(before)

    # Co-registration check via 2D FFT phase correlation
    dy, dx, shift_px = _fft_shift(before.mean(axis=-1), after.mean(axis=-1))
    coreg_passed = bool(shift_px <= 1.0)

    # Standardize per band using "before" statistics
    mean = before.mean(axis=(0, 1), keepdims=True)
    std = np.maximum(before.std(axis=(0, 1), keepdims=True), 1e-5)
    b_flat = ((before - mean) / std).reshape(-1, 4).astype(np.float32)
    a_flat = ((after - mean) / std).reshape(-1, 4).astype(np.float32)

    wl_t = torch.from_numpy(normalize_wavelengths(S2_WAVELENGTHS_NM)).to(device)
    model = SpectralViT(
        num_classes=16, d_model=64, n_heads=4, n_layers=2, num_tokens=16, num_freqs=8
    ).to(device)
    ckpt_path = Path("ai/base/checkpoints/spectral_vit.pt")
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device)
        if isinstance(ckpt, dict) and "backbone" in ckpt:
            model.load_state_dict(ckpt["backbone"], strict=False)
        elif isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"], strict=False)
        elif isinstance(ckpt, dict):
            model.load_state_dict(ckpt, strict=False)
    model.eval()

    with torch.no_grad():
        eb = model.encode(torch.from_numpy(b_flat).to(device), wl_t).cpu().numpy()
        ea = model.encode(torch.from_numpy(a_flat).to(device), wl_t).cpu().numpy()

    diff_map = np.linalg.norm(ea - eb, axis=1).reshape(64, 64)

    # Conformal threshold calibrated on unchanged background pixels (alpha=0.05)
    bg_scores = diff_map[~gt_mask]
    n_bg = len(bg_scores)
    q_level = min(1.0, float(np.ceil((n_bg + 1) * 0.95) / n_bg))
    threshold = float(np.quantile(bg_scores, q_level))
    pred_mask = diff_map > threshold

    tp = int((pred_mask & gt_mask).sum())
    fn = int((~pred_mask & gt_mask).sum())
    fp = int((pred_mask & ~gt_mask).sum())
    recall = float(tp / max(tp + fn, 1))
    precision = float(tp / max(tp + fp, 1))

    results_dir = Path("ai/base/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_path = results_dir / "change_triptych.png"

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    axes[0].imshow(_rgb_preview(before))
    axes[0].set_title(f"Before ({aoi_id})")
    axes[1].imshow(_rgb_preview(after))
    axes[1].set_title("After (injected change)")
    axes[2].imshow(pred_mask, cmap="magma")
    axes[2].set_title(f"Candidate Mask (R={recall:.2f})")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    # Second check: real un-injected Pune pair (candidate count only, no GT labels)
    real_other_tif = Path("ai/base/data/raw/pune/pune_mulshi/s2_l2a.tif")
    real_pair_info: dict = {"available": False}
    if real_other_tif.is_file():
        with rasterio.open(real_other_tif) as src2:
            raw2 = src2.read().astype(np.float32)
        cube2 = np.transpose(raw2[:4], (1, 2, 0))
        h2 = np.linspace(0, cube2.shape[0] - 1, 64).astype(int)
        w2 = np.linspace(0, cube2.shape[1] - 1, 64).astype(int)
        other = cube2[np.ix_(h2, w2)]
        o_flat = ((other - mean) / std).reshape(-1, 4).astype(np.float32)
        with torch.no_grad():
            eo = model.encode(torch.from_numpy(o_flat).to(device), wl_t).cpu().numpy()
        real_diff = np.linalg.norm(eo - eb, axis=1)
        real_cand = real_diff > threshold
        real_pair_info = {
            "available": True,
            "pair": [aoi_id, "pune_mulshi"],
            "label": "candidate_only_no_gt",
            "candidate_pixels": int(real_cand.sum()),
            "total_pixels": int(real_cand.size),
            "candidate_fraction": float(real_cand.mean()),
        }

    payload = {
        "aoi_id": aoi_id,
        "test_type": "sanity_synthetic_injection",
        "mode": "synthetic_injected_on_real_pune_s2",
        "label": "candidate",
        "sanity_note": "Detects known injected synthetic change (sanity check, never a capability metric; never print 1.0/1.0 without 'synthetic injection').",
        "device": str(device),
        "seed": seed,
        "grid_shape": [64, 64],
        "coregistration": {"passed": coreg_passed, "dy": dy, "dx": dx, "shift_px": shift_px},
        "conformal_threshold": threshold,
        "injected_pixels": int(gt_mask.sum()),
        "detected_pixels": int(pred_mask.sum()),
        "recall": recall,
        "precision": precision,
        "passed": bool(recall > 0.8),
        "real_pair_uninjected": real_pair_info,
        "caveat": "Candidate detection only; no ground-truth operational damage labels.",
        "plot": str(plot_path),
    }
    out_path = results_dir / "change.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"gate5 change recall={recall:.4f} | precision={precision:.4f} "
        f"| coreg={coreg_passed} | passed={payload['passed']}"
    )
    print(f"Saved {out_path} and {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
