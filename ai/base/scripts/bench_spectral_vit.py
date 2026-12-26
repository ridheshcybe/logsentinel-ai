"""Benchmark single-sample CPU latency of shared SpectralViT checkpoint on 204 and 200 bands."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from ai.base.data.wavelengths import (
    INDIAN_PINES_WAVELENGTHS_NM,
    SALINAS_WAVELENGTHS_NM,
    normalize_wavelengths,
)
from ai.base.models.spectral_vit import SpectralViT


def _bench_cpu(model: SpectralViT, x: torch.Tensor, wl: torch.Tensor, *, warmup: int = 10, iters: int = 100) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model.encode(x, wl)
    times_ms: list[float] = []
    with torch.no_grad():
        for _ in range(iters):
            t0 = time.perf_counter()
            model.encode(x, wl)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": float(np.median(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
    }


def main() -> int:
    ckpt_path = Path("ai/base/checkpoints/spectral_vit.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = SpectralViT(
        num_classes=16, d_model=64, n_heads=4, n_layers=2, num_tokens=16, num_freqs=8
    )
    if isinstance(ckpt, dict) and "backbone" in ckpt:
        model.load_state_dict(ckpt["backbone"], strict=False)
    elif isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=False)
    elif isinstance(ckpt, dict):
        model.load_state_dict(ckpt, strict=False)
    model.eval()

    torch.manual_seed(42)
    x_sal = torch.randn(1, 204)
    wl_sal = torch.from_numpy(normalize_wavelengths(SALINAS_WAVELENGTHS_NM))
    x_ip = torch.randn(1, 200)
    wl_ip = torch.from_numpy(normalize_wavelengths(INDIAN_PINES_WAVELENGTHS_NM))

    sal_lat = _bench_cpu(model, x_sal, wl_sal)
    ip_lat = _bench_cpu(model, x_ip, wl_ip)

    payload = {
        "checkpoint": str(ckpt_path),
        "device": "cpu",
        "dtype": "float32",
        "warmup_iters": 10,
        "bench_iters": 100,
        "salinas_204_bands": sal_lat,
        "indian_pines_200_bands": ip_lat,
        "note": "Measured backbone.encode() forward pass for single-sample CPU latency; classifier head adds negligible overhead.",
    }
    out_path = Path("ai/base/results/spectral_vit_latency.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"spectral_vit cpu | salinas(204)={sal_lat['median_ms']:.3f}ms (p95={sal_lat['p95_ms']:.3f}ms) "
        f"| indian_pines(200)={ip_lat['median_ms']:.3f}ms (p95={ip_lat['p95_ms']:.3f}ms)"
    )
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
