"""Goal 2: Self-supervised masked spectral pretraining on Salinas (204) + Indian Pines (200)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from tqdm import tqdm

from ai.base.config import Config
from ai.base.data.indian_pines import load_indian_pines
from ai.base.data.salinas import load_salinas
from ai.base.data.splits import per_class_spatial_split
from ai.base.data.wavelengths import (
    INDIAN_PINES_WAVELENGTHS_NM,
    SALINAS_WAVELENGTHS_NM,
    normalize_wavelengths,
)
from ai.base.device import get_device
from ai.base.models.spectral_vit import SpectralViT


def masked_reconstruction_loss(
    backbone: SpectralViT,
    decoder: nn.Module,
    x: torch.Tensor,
    wl: torch.Tensor,
    *,
    mask_ratio: float = 0.4,
) -> torch.Tensor:
    """Randomly mask spectral bands, encode with shared SpectralViT, compute MSE on masked bands."""
    mask = torch.rand_like(x) < mask_ratio
    if not mask.any():
        mask[:, 0] = True
    x_masked = x.masked_fill(mask, 0.0)
    feats = backbone.encode(x_masked, wl)
    recon = decoder(feats)
    diff = (recon - x) ** 2
    return diff[mask].mean()


def _prepare_dataset(
    X: np.ndarray,
    y: np.ndarray,
    coords: np.ndarray,
    *,
    grid_shape: tuple[int, int],
    buffer_cols: int,
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    splits, _ = per_class_spatial_split(
        y,
        coords,
        grid_shape=grid_shape,
        train_ratio=0.70,
        buffer_cols=buffer_cols,
        patch_size=patch_size,
    )
    tr, te = splits["train"], splits["test"]
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[tr]).astype(np.float32, copy=False)
    X_te = scaler.transform(X[te]).astype(np.float32, copy=False)
    y_tr = (y[tr] - 1).astype(np.int64, copy=False)
    y_te = (y[te] - 1).astype(np.int64, copy=False)
    return X_tr, y_tr, X_te, y_te


def _linear_probe(
    backbone: SpectralViT,
    X_tr_t: torch.Tensor,
    y_tr_t: torch.Tensor,
    X_te_t: torch.Tensor,
    y_te_np: np.ndarray,
    wl_t: torch.Tensor,
    *,
    num_classes: int = 16,
    epochs: int = 60,
    lr: float = 1e-2,
    batch_size: int = 512,
) -> tuple[float, float]:
    """Freeze backbone, train linear head on Salinas train split, evaluate on Salinas test split."""
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        tr_feats = torch.cat(
            [backbone.encode(X_tr_t[i : i + batch_size], wl_t) for i in range(0, X_tr_t.shape[0], batch_size)],
            dim=0,
        )
        te_feats = torch.cat(
            [backbone.encode(X_te_t[i : i + batch_size], wl_t) for i in range(0, X_te_t.shape[0], batch_size)],
            dim=0,
        )

    head = nn.Linear(tr_feats.shape[1], num_classes).to(tr_feats.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    head.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(head(tr_feats), y_tr_t)
        loss.backward()
        optimizer.step()

    head.eval()
    with torch.no_grad():
        preds = head(te_feats).argmax(dim=1).cpu().numpy()

    oa = float(accuracy_score(y_te_np, preds))
    mf1 = float(f1_score(y_te_np, preds, labels=list(range(num_classes)), average="macro", zero_division=0))
    return oa, mf1


def main() -> int:
    cfg = Config()
    seed = cfg.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()

    X_sal, y_sal, coords_sal = load_salinas(cfg, drop_background=True)
    X_ip, y_ip, coords_ip = load_indian_pines(drop_background=True)

    X_sal_tr, y_sal_tr, X_sal_te, y_sal_te = _prepare_dataset(
        X_sal, y_sal, coords_sal, grid_shape=(512, 217), buffer_cols=9, patch_size=9
    )
    X_ip_tr, _y_ip_tr, _X_ip_te, _y_ip_te = _prepare_dataset(
        X_ip, y_ip, coords_ip, grid_shape=(145, 145), buffer_cols=0, patch_size=1
    )

    wl_sal = torch.from_numpy(normalize_wavelengths(SALINAS_WAVELENGTHS_NM)).to(device)
    wl_ip = torch.from_numpy(normalize_wavelengths(INDIAN_PINES_WAVELENGTHS_NM)).to(device)

    X_sal_tr_t = torch.from_numpy(X_sal_tr).to(device)
    y_sal_tr_t = torch.from_numpy(y_sal_tr).to(device)
    X_sal_te_t = torch.from_numpy(X_sal_te).to(device)
    X_ip_tr_t = torch.from_numpy(X_ip_tr).to(device)

    backbone = SpectralViT(
        num_classes=16, d_model=64, n_heads=4, n_layers=2, num_tokens=16, num_freqs=8
    ).to(device)
    dec_sal = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, X_sal_tr.shape[1])).to(device)
    dec_ip = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, X_ip_tr.shape[1])).to(device)

    optimizer = torch.optim.AdamW(
        list(backbone.parameters()) + list(dec_sal.parameters()) + list(dec_ip.parameters()),
        lr=3e-3,
        weight_decay=1e-4,
    )

    epochs = 25
    batch_size = 512
    mask_ratio = 0.4
    rng = np.random.default_rng(seed)
    final_mse = 0.0

    pbar = tqdm(
        range(1, epochs + 1),
        desc="gate2 ssl pretrain",
        file=sys.stderr,
        disable=not sys.stderr.isatty(),
    )
    for epoch in pbar:
        backbone.train()
        dec_sal.train()
        dec_ip.train()
        sal_perm = torch.from_numpy(rng.permutation(X_sal_tr_t.shape[0])).to(device)
        ip_perm = torch.from_numpy(rng.permutation(X_ip_tr_t.shape[0])).to(device)
        losses: list[float] = []
        n_steps = max(1, X_sal_tr_t.shape[0] // batch_size)
        for step in range(n_steps):
            s_idx = sal_perm[(step * batch_size) % X_sal_tr_t.shape[0] :][:batch_size]
            if s_idx.shape[0] == 0:
                continue
            i_start = (step * batch_size) % max(1, X_ip_tr_t.shape[0] - batch_size)
            i_idx = ip_perm[i_start : i_start + min(batch_size, X_ip_tr_t.shape[0])]

            optimizer.zero_grad()
            loss_sal = masked_reconstruction_loss(
                backbone, dec_sal, X_sal_tr_t[s_idx], wl_sal, mask_ratio=mask_ratio
            )
            loss_ip = masked_reconstruction_loss(
                backbone, dec_ip, X_ip_tr_t[i_idx], wl_ip, mask_ratio=mask_ratio
            )
            loss = 0.5 * (loss_sal + loss_ip)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        final_mse = float(np.mean(losses)) if losses else 0.0
        pbar.set_postfix(epoch=epoch, mse=f"{final_mse:.4f}")

    ckpt_path = Path("ai/base/checkpoints/pretrained_vit.pt")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"backbone": backbone.state_dict(), "seed": seed, "epochs": epochs, "mask_ratio": mask_ratio}, ckpt_path)

    torch.manual_seed(seed)
    pre_oa, pre_mf1 = _linear_probe(backbone, X_sal_tr_t, y_sal_tr_t, X_sal_te_t, y_sal_te, wl_sal)

    torch.manual_seed(seed)
    rand_backbone = SpectralViT(
        num_classes=16, d_model=64, n_heads=4, n_layers=2, num_tokens=16, num_freqs=8
    ).to(device)
    rand_oa, rand_mf1 = _linear_probe(rand_backbone, X_sal_tr_t, y_sal_tr_t, X_sal_te_t, y_sal_te, wl_sal)

    oa_gain = pre_oa - rand_oa
    payload = {
        "dataset": "salinas+indian_pines",
        "probe_dataset": "salinas",
        "device": str(device),
        "seed": seed,
        "epochs": epochs,
        "mask_ratio": mask_ratio,
        "final_recon_mse": final_mse,
        "pretrained_linear_probe_oa": pre_oa,
        "pretrained_linear_probe_macro_f1": pre_mf1,
        "random_init_linear_probe_oa": rand_oa,
        "random_init_linear_probe_macro_f1": rand_mf1,
        "oa_gain": oa_gain,
        "passed": bool(oa_gain > 0.0),
        "checkpoint": str(ckpt_path),
    }
    results_dir = Path("ai/base/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "gate2.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"gate2 ssl mse={final_mse:.4f} | pre_oa={pre_oa:.6f} | rand_oa={rand_oa:.6f} "
        f"| gain={oa_gain:+.6f} | passed={payload['passed']}"
    )
    print(f"Saved {out_path} and {ckpt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
