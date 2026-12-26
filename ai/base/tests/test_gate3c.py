"""Gate 3c tests for ModalityDropoutFusion, calibration, and cloud-robustness curve."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ai.base.calibration import (
    TemperatureScaler,
    cloud_robustness_curve,
    expected_calibration_error,
)
from ai.base.data.wavelengths import SALINAS_WAVELENGTHS_NM, normalize_wavelengths
from ai.base.device import get_device
from ai.base.models.fusion import ModalityDropoutFusion


def test_fusion_modality_dropout_and_masks() -> None:
    torch.manual_seed(42)
    device = get_device()
    model = ModalityDropoutFusion(sar_channels=2, num_classes=16, d_model=64).to(device)
    wl = torch.from_numpy(normalize_wavelengths(SALINAS_WAVELENGTHS_NM)).to(device)
    x_opt = torch.randn(8, 204, dtype=torch.float32, device=device)
    x_sar = torch.randn(8, 2, dtype=torch.float32, device=device)

    model.train()
    out_train = model(x_opt, wl, x_sar)
    assert out_train.shape == (8, 16) and torch.isfinite(out_train).all()

    model.eval()
    opt_only = model(
        x_opt,
        wl,
        x_sar,
        opt_mask=torch.ones(8, dtype=torch.bool, device=device),
        sar_mask=torch.zeros(8, dtype=torch.bool, device=device),
    )
    sar_only = model(
        x_opt,
        wl,
        x_sar,
        opt_mask=torch.zeros(8, dtype=torch.bool, device=device),
        sar_mask=torch.ones(8, dtype=torch.bool, device=device),
    )
    assert opt_only.shape == (8, 16) and torch.isfinite(opt_only).all()
    assert sar_only.shape == (8, 16) and torch.isfinite(sar_only).all()


def test_temperature_scaler_and_ece() -> None:
    torch.manual_seed(42)
    logits = torch.randn(200, 16, dtype=torch.float32) * 5.0
    labels = torch.randint(0, 16, (200,), dtype=torch.int64)

    nll_before = float(nn.CrossEntropyLoss()(logits, labels).item())
    scaler = TemperatureScaler()
    nll_after = scaler.fit(logits, labels)
    assert nll_after <= nll_before + 1e-5

    probs = torch.softmax(scaler(logits), dim=1).detach().numpy()
    ece = expected_calibration_error(probs, labels.numpy())
    assert 0.0 <= ece <= 1.0


def test_cloud_robustness_curve() -> None:
    torch.manual_seed(42)
    device = get_device()
    model = ModalityDropoutFusion(sar_channels=2, num_classes=16, d_model=64).to(device)
    wl = torch.from_numpy(normalize_wavelengths(SALINAS_WAVELENGTHS_NM)).to(device)
    x_opt = torch.randn(32, 204, dtype=torch.float32, device=device)
    x_sar = torch.randn(32, 2, dtype=torch.float32, device=device)
    y = np.random.default_rng(42).integers(0, 16, size=32)

    curve = cloud_robustness_curve(model, x_opt, wl, x_sar, y)
    assert [pt["cloud_fraction"] for pt in curve] == [0.0, 0.25, 0.5, 0.75, 1.0]
    for pt in curve:
        assert 0.0 <= pt["oa"] <= 1.0
        assert 0.0 <= pt["macro_f1"] <= 1.0
