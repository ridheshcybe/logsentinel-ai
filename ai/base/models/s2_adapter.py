"""Sentinel-2 4-band (B02, B03, B04, B08) adapter for the wavelength-conditioned SpectralViT.

Explicitly marks which positions on the 204-band reference spectral grid are
'measured' (4 Sentinel-2 10m bands) vs 'imputed' (200 unmeasured hyperspectral bands).
Never runs the 204-band Salinas input directly on 4-band Sentinel-2 imagery.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ai.base.data.wavelengths import SALINAS_WAVELENGTHS_NM, normalize_wavelengths
from ai.base.device import get_device
from ai.base.models.spectral_vit import SpectralViT

S2_10M_BANDS: list[tuple[str, float]] = [
    ("B02", 490.0),
    ("B03", 560.0),
    ("B04", 665.0),
    ("B08", 842.0),
]


def map_s2_to_spectral_positions(
    ref_wavelengths_nm: np.ndarray = SALINAS_WAVELENGTHS_NM,
) -> dict[str, Any]:
    """Map the 4 measured S2 10m bands to nearest positions on the reference spectral grid."""
    ref = np.asarray(ref_wavelengths_nm, dtype=np.float32)
    measured_indices: list[int] = []
    measured_details: list[dict[str, Any]] = []
    for name, wl_nm in S2_10M_BANDS:
        idx = int(np.argmin(np.abs(ref - np.float32(wl_nm))))
        measured_indices.append(idx)
        measured_details.append(
            {
                "band": name,
                "wavelength_nm": float(wl_nm),
                "nearest_ref_index": idx,
                "nearest_ref_nm": float(ref[idx]),
                "status": "measured",
            }
        )

    measured_set = set(measured_indices)
    imputed_count = int(len(ref) - len(measured_set))
    return {
        "reference_bands": int(len(ref)),
        "measured_count": int(len(measured_details)),
        "imputed_count": imputed_count,
        "measured_indices": measured_indices,
        "measured_bands": measured_details,
        "note": (
            f"{len(measured_details)} bands measured by Sentinel-2 10m (B02,B03,B04,B08); "
            f"{imputed_count} hyperspectral positions imputed/absent."
        ),
    }


def infer_s2_tile(
    s2_cube: np.ndarray,
    *,
    checkpoint_path: Path = Path("ai/base/checkpoints/spectral_vit.pt"),
    max_pixels: int = 2048,
    seed: int = 42,
) -> dict[str, Any]:
    """Run wavelength-conditioned SpectralViT on the 4 measured S2 bands (no 204-band padding)."""
    cube = np.asarray(s2_cube, dtype=np.float32)
    assert cube.ndim == 3 and cube.shape[0] == 4, (
        f"Expected S2 cube shape (4, H, W), got {cube.shape}"
    )

    mapping = map_s2_to_spectral_positions()
    pixels = cube.reshape(4, -1).T  # (H*W, 4)
    finite_mask = np.isfinite(pixels).all(axis=1) & (pixels.max(axis=1) > 0.0)
    valid = pixels[finite_mask]
    if len(valid) == 0:
        return {
            "status": "no_valid_pixels",
            "n_pixels_sampled": 0,
            "mean_confidence": 0.0,
            "top_class": None,
            "spectral_mapping": mapping,
        }

    rng = np.random.default_rng(seed)
    if len(valid) > max_pixels:
        chosen = rng.choice(len(valid), size=max_pixels, replace=False)
        sample = valid[chosen]
    else:
        sample = valid

    # Scale DN reflectance to zero-mean unit-std per band for tokenizer stability.
    mean = sample.mean(axis=0, keepdims=True)
    std = np.maximum(sample.std(axis=0, keepdims=True), np.float32(1e-6))
    sample_norm = ((sample - mean) / std).astype(np.float32, copy=False)

    wl_s2 = np.array([wl for _, wl in S2_10M_BANDS], dtype=np.float32)
    wl_norm = normalize_wavelengths(wl_s2)

    device = get_device()
    model = SpectralViT(
        num_classes=16, d_model=64, n_heads=4, n_layers=2, num_tokens=16, num_freqs=8
    ).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["backbone"])
    model.eval()

    with torch.no_grad():
        x_t = torch.from_numpy(sample_norm).to(device)
        wl_t = torch.from_numpy(wl_norm).to(device)
        logits = model(x_t, wl_t)
        probs = torch.softmax(logits, dim=1).cpu().numpy()

    preds = probs.argmax(axis=1) + 1  # 1..16
    confs = probs.max(axis=1)
    vals, counts = np.unique(preds, return_counts=True)
    top_class = int(vals[int(np.argmax(counts))])
    class_hist = {str(int(v)): int(c) for v, c in zip(vals, counts)}

    return {
        "status": "ok",
        "domain_warning": "Salinas-trained weights evaluated on 4 measured S2 bands only (zero-shot spectral adaptation).",
        "n_pixels_sampled": int(len(sample)),
        "mean_confidence": float(confs.mean()),
        "min_confidence": float(confs.min()),
        "max_confidence": float(confs.max()),
        "top_class": top_class,
        "class_histogram": class_hist,
        "spectral_mapping": mapping,
    }
