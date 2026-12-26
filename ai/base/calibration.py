"""Gate 3c: Expected Calibration Error, Temperature Scaling, and Cloud-Robustness Curve."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from ai.base.models.fusion import ModalityDropoutFusion


def expected_calibration_error(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    n_bins: int = 15,
) -> float:
    """Compute top-label Expected Calibration Error (ECE)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    confidences = p.max(axis=1)
    predictions = p.argmax(axis=1)
    accuracies = (predictions == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidences > lo) & (confidences <= hi) if lo > 0.0 else (confidences >= lo) & (confidences <= hi)
        if np.any(in_bin):
            weight = float(in_bin.sum()) / n
            ece += weight * abs(float(accuracies[in_bin].mean()) - float(confidences[in_bin].mean()))
    return float(ece)


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling minimizing validation NLL."""

    def __init__(self, init_temp: float = 1.0) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor(float(np.log(init_temp)), dtype=torch.float32))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temp).clamp(min=1e-2, max=100.0)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor) -> float:
        """Fit temperature on validation logits and return final NLL."""
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.log_temp], lr=0.05, max_iter=50)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = criterion(self.forward(val_logits), val_labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            return float(criterion(self.forward(val_logits), val_labels).item())


def cloud_robustness_curve(
    model: ModalityDropoutFusion,
    X_opt: torch.Tensor,
    wl_opt: torch.Tensor,
    X_sar: torch.Tensor,
    y_true: np.ndarray,
    *,
    num_classes: int = 16,
    cloud_fractions: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    seed: int = 42,
) -> list[dict[str, float]]:
    """Evaluate OA and macro-F1 as optical modality is progressively occluded by cloud."""
    model.eval()
    n = X_opt.shape[0]
    device = X_opt.device
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)

    curve: list[dict[str, float]] = []
    with torch.no_grad():
        for frac in cloud_fractions:
            n_cloud = int(round(frac * n))
            opt_mask = torch.ones(n, dtype=torch.bool, device=device)
            if n_cloud > 0:
                cloud_idx = torch.from_numpy(order[:n_cloud]).to(device)
                opt_mask[cloud_idx] = False
            sar_mask = torch.ones(n, dtype=torch.bool, device=device)

            logits = model(X_opt, wl_opt, X_sar, opt_mask=opt_mask, sar_mask=sar_mask)
            preds = logits.argmax(dim=1).cpu().numpy()
            oa = float(accuracy_score(y_true, preds))
            mf1 = float(
                f1_score(
                    y_true,
                    preds,
                    labels=list(range(num_classes)),
                    average="macro",
                    zero_division=0,
                )
            )
            curve.append({"cloud_fraction": float(frac), "oa": oa, "macro_f1": mf1})
    return curve
