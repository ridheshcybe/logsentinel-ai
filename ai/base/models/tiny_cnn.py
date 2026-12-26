"""T3: 3-layer 1D CNN over PCA-30 input, fixed seed, no dropout, float32 on device."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn
from tqdm import tqdm

from ai.base.config import Config
from ai.base.data.salinas import load_salinas
from ai.base.data.splits import per_class_spatial_split
from ai.base.device import get_device


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds for NumPy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TinyCNN(nn.Module):
    """3-layer 1D CNN with no dropout, designed to be able to overfit small subsets."""

    def __init__(
        self,
        input_dim: int = 30,
        num_classes: int = 16,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {input_dim}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")

        set_seed(seed)
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * input_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        elif x.ndim != 3:
            raise ValueError(f"Expected 2D or 3D input tensor, got shape {tuple(x.shape)}")
        return self.net(x)


def train_tiny_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    num_classes: int = 16,
    steps: int = 100,
    lr: float = 1e-2,
    seed: int = 42,
    desc: str = "tiny_cnn",
    device: torch.device | None = None,
) -> tuple[TinyCNN, float]:
    """Train TinyCNN in float32 on device with Adam and CrossEntropyLoss."""
    dev = device if device is not None else get_device()
    set_seed(seed)
    model = TinyCNN(
        input_dim=int(X_train.shape[1]),
        num_classes=num_classes,
        seed=seed,
    ).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    x_t = torch.from_numpy(np.asarray(X_train, dtype=np.float32)).to(dev)
    y_t = torch.from_numpy(np.asarray(y_train, dtype=np.int64)).to(dev)

    model.train()
    pbar = tqdm(
        range(steps),
        desc=desc,
        file=sys.stderr,
        disable=not sys.stderr.isatty(),
    )
    for _ in pbar:
        optimizer.zero_grad()
        logits = model(x_t)
        loss = criterion(logits, y_t)
        loss.backward()
        optimizer.step()
        step_acc = float((logits.detach().argmax(dim=1) == y_t).float().mean().item())
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{step_acc:.4f}")

    model.eval()
    with torch.no_grad():
        train_acc = float((model(x_t).argmax(dim=1) == y_t).float().mean().item())
    return model, train_acc


def save_checkpoint(
    model: TinyCNN,
    path: Path = Path("ai/base/checkpoints/tiny_cnn.pt"),
) -> Path:
    """Save TinyCNN state dict and metadata to path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "input_dim": model.input_dim,
            "num_classes": model.num_classes,
            "state_dict": model.state_dict(),
        },
        path,
    )
    return path


def main() -> int:
    cfg = Config()
    device = get_device()
    X, y, coords = load_salinas(cfg, drop_background=True)
    splits, _ = per_class_spatial_split(
        y,
        coords,
        grid_shape=(512, 217),
        train_ratio=cfg.train_ratio,
        buffer_cols=cfg.buffer_cols,
        patch_size=cfg.patch_size,
    )
    train_idx, test_idx = splits["train"], splits["test"]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X[train_idx])
    X_test_scaled = scaler.transform(X[test_idx])

    pca = PCA(n_components=30, random_state=cfg.seed)
    X_train_pca = pca.fit_transform(X_train_scaled).astype(np.float32, copy=False)
    X_test_pca = pca.transform(X_test_scaled).astype(np.float32, copy=False)

    y_train = (y[train_idx] - 1).astype(np.int64, copy=False)
    y_test = (y[test_idx] - 1).astype(np.int64, copy=False)

    model, train_acc = train_tiny_cnn(
        X_train_pca,
        y_train,
        num_classes=cfg.num_classes,
        steps=100,
        lr=1e-2,
        seed=cfg.seed,
        desc="tiny_cnn",
        device=device,
    )
    model.eval()
    with torch.no_grad():
        x_test_t = torch.from_numpy(X_test_pca).to(device)
        y_test_t = torch.from_numpy(y_test).to(device)
        test_oa = float((model(x_test_t).argmax(dim=1) == y_test_t).float().mean().item())

    ckpt_path = save_checkpoint(model, cfg.checkpoints_dir / "tiny_cnn.pt")
    print(f"device={device}")
    print(f"train_acc={train_acc:.6f} | test_oa={test_oa:.6f}")
    print(f"Saved checkpoint to {ckpt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
