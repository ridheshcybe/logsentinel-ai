"""Goal 9: On-Device Deployment — dynamic INT8 quantization, latency, and accuracy delta."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn

from ai.base.data.sar import linear_to_db, standardize_sar_db
from ai.base.data.wavelengths import normalize_wavelengths
from ai.base.models.fusion import ModalityDropoutFusion


def _bench_latency(
    model: nn.Module,
    x_opt: torch.Tensor,
    wl: torch.Tensor,
    x_sar: torch.Tensor,
    *,
    iters: int = 100,
) -> dict[str, float]:
    model.eval()
    opt_mask = torch.ones(1, dtype=torch.bool, device=x_opt.device)
    sar_mask = torch.ones(1, dtype=torch.bool, device=x_opt.device)
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            model(x_opt, wl, x_sar, opt_mask=opt_mask, sar_mask=sar_mask)
    times_ms: list[float] = []
    with torch.no_grad():
        for _ in range(iters):
            t0 = time.perf_counter()
            model(x_opt, wl, x_sar, opt_mask=opt_mask, sar_mask=sar_mask)
            if x_opt.device.type == "mps":
                torch.mps.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": float(np.median(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
    }


def _eval_oa(model: nn.Module, X_opt: np.ndarray, wl: torch.Tensor, X_sar: np.ndarray, y_te: np.ndarray) -> float:
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(y_te), 2048):
            xo = torch.from_numpy(X_opt[i : i + 2048])
            xs = torch.from_numpy(X_sar[i : i + 2048])
            mask = torch.ones(xo.shape[0], dtype=torch.bool)
            preds.append(model(xo, wl, xs, opt_mask=mask, sar_mask=mask).argmax(dim=1).numpy())
    return float(accuracy_score(y_te, np.concatenate(preds)))


def main() -> int:
    seed = 42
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
    sub_tr, _ = next(splitter.split(X_tr_opt_all, y_tr_all))
    opt_scaler = StandardScaler()
    opt_scaler.fit(X_tr_opt_all[sub_tr])
    X_opt_te = opt_scaler.transform(hsi[te_coords[:, 0], te_coords[:, 1]]).astype(np.float32, copy=False)
    _, X_sar_te = standardize_sar_db(X_tr_sar_all[sub_tr], sar_db[te_coords[:, 0], te_coords[:, 1]])
    wl_cpu = torch.from_numpy(normalize_wavelengths(np.linspace(400.0, 2500.0, hsi.shape[2], dtype=np.float32)))

    ckpt = torch.load("ai/base/checkpoints/fusion_augsburg.pt", map_location="cpu")
    model_fp32 = ModalityDropoutFusion(sar_channels=int(sar.shape[2]), num_classes=7, d_model=64, n_heads=4, n_layers=2)
    model_fp32.load_state_dict(ckpt["model"])
    model_fp32.eval()

    x_opt_1 = torch.from_numpy(X_opt_te[:1])
    x_sar_1 = torch.from_numpy(X_sar_te[:1])
    lat_cpu_fp32 = _bench_latency(model_fp32, x_opt_1, wl_cpu, x_sar_1)
    oa_fp32 = _eval_oa(model_fp32, X_opt_te, wl_cpu, X_sar_te, y_te)

    # Dynamic INT8 quantization on CPU
    if "qnnpack" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "qnnpack"
    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)
    model_int8 = torch.ao.quantization.quantize_dynamic(model_fp32, {nn.Linear}, dtype=torch.qint8)
    lat_cpu_int8 = _bench_latency(model_int8, x_opt_1, wl_cpu, x_sar_1)
    oa_int8 = _eval_oa(model_int8, X_opt_te, wl_cpu, X_sar_te, y_te)

    lat_mps_fp32 = None
    if torch.backends.mps.is_available():
        mps = torch.device("mps")
        model_mps = ModalityDropoutFusion(sar_channels=int(sar.shape[2]), num_classes=7, d_model=64, n_heads=4, n_layers=2).to(mps)
        model_mps.load_state_dict(ckpt["model"])
        lat_mps_fp32 = _bench_latency(model_mps, x_opt_1.to(mps), wl_cpu.to(mps), x_sar_1.to(mps))

    payload = {
        "dataset": "augsburg",
        "quantization": "dynamic_int8_linear",
        "claim": "on-device readiness",
        "speedup_note": "At this model size INT8 matches float32 accuracy but does not speed up CPU inference; no mobile device tested.",
        "float32_test_oa": oa_fp32,
        "int8_test_oa": oa_int8,
        "oa_delta": float(oa_int8 - oa_fp32),
        "latency_cpu_fp32": lat_cpu_fp32,
        "latency_cpu_int8": lat_cpu_int8,
        "latency_mps_fp32": lat_mps_fp32,
        "phone_benchmark": "not_measured_no_device_attached",
        "caveat": "Quantization accuracy cost is reported explicitly; mobile phone latency was not measured on this host.",
    }
    out_path = Path("ai/base/results/ondevice.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"gate9 fp32_oa={oa_fp32:.4f} | int8_oa={oa_int8:.4f} | delta={oa_int8-oa_fp32:+.4f} "
        f"| cpu_fp32={lat_cpu_fp32['median_ms']:.2f}ms | cpu_int8={lat_cpu_int8['median_ms']:.2f}ms"
    )
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
