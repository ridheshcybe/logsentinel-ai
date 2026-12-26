"""Gate 1 T3: Joint shared-backbone SpectralViT training on Salinas (204) and Indian Pines (200)."""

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


def _evaluate(
    backbone: SpectralViT,
    head: nn.Module,
    X_t: torch.Tensor,
    y_np: np.ndarray,
    wl_t: torch.Tensor,
    *,
    batch_size: int = 512,
) -> tuple[float, float]:
    backbone.eval()
    head.eval()
    preds_all: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, X_t.shape[0], batch_size):
            feats = backbone.encode(X_t[i : i + batch_size], wl_t)
            preds_all.append(head(feats).argmax(dim=1).cpu().numpy())
    preds = np.concatenate(preds_all)
    oa = float(accuracy_score(y_np, preds))
    mf1 = float(
        f1_score(y_np, preds, labels=list(range(16)), average="macro", zero_division=0)
    )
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
    X_ip_tr, y_ip_tr, X_ip_te, y_ip_te = _prepare_dataset(
        X_ip, y_ip, coords_ip, grid_shape=(145, 145), buffer_cols=0, patch_size=1
    )

    wl_sal = torch.from_numpy(normalize_wavelengths(SALINAS_WAVELENGTHS_NM)).to(device)
    wl_ip = torch.from_numpy(normalize_wavelengths(INDIAN_PINES_WAVELENGTHS_NM)).to(device)

    X_sal_tr_t = torch.from_numpy(X_sal_tr).to(device)
    y_sal_tr_t = torch.from_numpy(y_sal_tr).to(device)
    X_sal_te_t = torch.from_numpy(X_sal_te).to(device)

    X_ip_tr_t = torch.from_numpy(X_ip_tr).to(device)
    y_ip_tr_t = torch.from_numpy(y_ip_tr).to(device)
    X_ip_te_t = torch.from_numpy(X_ip_te).to(device)

    # Single shared wavelength-conditioned backbone with dataset-specific heads
    backbone = SpectralViT(
        num_classes=16, d_model=64, n_heads=4, n_layers=2, num_tokens=16, num_freqs=8
    ).to(device)
    head_sal = backbone.head
    head_ip = nn.Linear(64, 16).to(device)

    params = list(backbone.parameters()) + list(head_ip.parameters())
    optimizer = torch.optim.AdamW(params, lr=3e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    epochs = 15
    batch_size = 256
    rng = np.random.default_rng(seed)

    pbar = tqdm(
        range(1, epochs + 1),
        desc="gate1 SpectralViT",
        file=sys.stderr,
        disable=not sys.stderr.isatty(),
    )
    for epoch in pbar:
        backbone.train()
        head_ip.train()
        sal_perm = torch.from_numpy(rng.permutation(len(X_sal_tr))).to(device)
        ip_perm = torch.from_numpy(rng.permutation(len(X_ip_tr))).to(device)

        total_loss = 0.0
        n_batches = 0
        max_len = max(len(sal_perm), len(ip_perm))
        for start in range(0, max_len, batch_size):
            optimizer.zero_grad()
            loss = torch.tensor(0.0, device=device)

            s_idx = sal_perm[start : start + batch_size]
            if len(s_idx) > 0:
                feats_s = backbone.encode(X_sal_tr_t[s_idx], wl_sal)
                loss = loss + criterion(head_sal(feats_s), y_sal_tr_t[s_idx])

            i_idx = ip_perm[start : start + batch_size]
            if len(i_idx) > 0:
                feats_i = backbone.encode(X_ip_tr_t[i_idx], wl_ip)
                loss = loss + criterion(head_ip(feats_i), y_ip_tr_t[i_idx])

            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        pbar.set_postfix(epoch=epoch, loss=f"{total_loss / max(1, n_batches):.4f}")

    sal_oa, sal_mf1 = _evaluate(backbone, head_sal, X_sal_te_t, y_sal_te, wl_sal)
    ip_oa, ip_mf1 = _evaluate(backbone, head_ip, X_ip_te_t, y_ip_te, wl_ip)

    ckpt_path = cfg.checkpoints_dir / "spectral_vit.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "backbone": backbone.state_dict(),
            "head_ip": head_ip.state_dict(),
            "seed": seed,
            "epochs": epochs,
        },
        ckpt_path,
    )

    gate1 = {
        "seed": seed,
        "device": str(device),
        "epochs": epochs,
        "shared_backbone": True,
        "salinas": {
            "num_bands": 204,
            "n_train": int(len(X_sal_tr)),
            "n_test": int(len(X_sal_te)),
            "test_oa": sal_oa,
            "test_macro_f1": sal_mf1,
        },
        "indian_pines": {
            "num_bands": 200,
            "n_train": int(len(X_ip_tr)),
            "n_test": int(len(X_ip_te)),
            "test_oa": ip_oa,
            "test_macro_f1": ip_mf1,
        },
        "checkpoint": str(ckpt_path),
    }
    out_path = cfg.results_dir / "gate1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(gate1, indent=2) + "\n", encoding="utf-8")

    saved = json.loads(out_path.read_text(encoding="utf-8"))
    print("dataset      | bands | n_train | n_test | test_oa  | macro_f1")
    print("-------------+-------+---------+--------+----------+---------")
    for name in ("salinas", "indian_pines"):
        d = saved[name]
        print(
            f"{name:<12} | {d['num_bands']:5d} | {d['n_train']:7d} | {d['n_test']:6d} | "
            f"{d['test_oa']:.6f} | {d['test_macro_f1']:.6f}"
        )
    print(f"Saved {out_path} and {ckpt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
