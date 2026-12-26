"""Gate 3c T2: Augsburg ModalityDropoutFusion training, calibration, and cloud-robustness curve."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn
from tqdm import tqdm

from ai.base.calibration import TemperatureScaler, expected_calibration_error
from ai.base.data.sar import linear_to_db, standardize_sar_db
from ai.base.data.wavelengths import normalize_wavelengths
from ai.base.device import get_device
from ai.base.models.fusion import ModalityDropoutFusion


def _batched_logits(
    model: ModalityDropoutFusion,
    X_opt: torch.Tensor,
    wl_opt: torch.Tensor,
    X_sar: torch.Tensor,
    opt_mask: torch.Tensor,
    sar_mask: torch.Tensor,
    *,
    batch_size: int = 1024,
) -> torch.Tensor:
    model.eval()
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, X_opt.shape[0], batch_size):
            j = i + batch_size
            chunks.append(
                model(
                    X_opt[i:j],
                    wl_opt,
                    X_sar[i:j],
                    opt_mask=opt_mask[i:j],
                    sar_mask=sar_mask[i:j],
                ).cpu()
            )
    return torch.cat(chunks, dim=0)


def main() -> int:
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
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
    y_tr_all = gt[tr_coords[:, 0], tr_coords[:, 1]] - 1  # 0..6

    X_te_opt = hsi[te_coords[:, 0], te_coords[:, 1]]
    X_te_sar = sar_db[te_coords[:, 0], te_coords[:, 1]]
    y_te = gt[te_coords[:, 0], te_coords[:, 1]] - 1  # 0..6

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    sub_tr, sub_va = next(splitter.split(X_tr_opt_all, y_tr_all))

    opt_scaler = StandardScaler()
    X_opt_tr = opt_scaler.fit_transform(X_tr_opt_all[sub_tr]).astype(np.float32, copy=False)
    X_opt_va = opt_scaler.transform(X_tr_opt_all[sub_va]).astype(np.float32, copy=False)
    X_opt_te = opt_scaler.transform(X_te_opt).astype(np.float32, copy=False)

    X_sar_tr, X_sar_va = standardize_sar_db(X_tr_sar_all[sub_tr], X_tr_sar_all[sub_va])
    _, X_sar_te = standardize_sar_db(X_tr_sar_all[sub_tr], X_te_sar)

    y_tr = y_tr_all[sub_tr].astype(np.int64, copy=False)
    y_va = y_tr_all[sub_va].astype(np.int64, copy=False)

    wl_np = normalize_wavelengths(np.linspace(400.0, 2500.0, hsi.shape[2], dtype=np.float32))
    wl_t = torch.from_numpy(wl_np).to(device)

    X_opt_tr_t = torch.from_numpy(X_opt_tr).to(device)
    X_sar_tr_t = torch.from_numpy(X_sar_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)

    X_opt_va_t = torch.from_numpy(X_opt_va).to(device)
    X_sar_va_t = torch.from_numpy(X_sar_va).to(device)
    y_va_t = torch.from_numpy(y_va)

    X_opt_te_t = torch.from_numpy(X_opt_te).to(device)
    X_sar_te_t = torch.from_numpy(X_sar_te).to(device)

    model = ModalityDropoutFusion(
        sar_channels=int(sar.shape[2]),
        num_classes=7,
        d_model=64,
        n_heads=4,
        n_layers=2,
        p_drop_opt=0.25,
        p_drop_sar=0.15,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    epochs = 80
    pbar = tqdm(
        range(1, epochs + 1),
        desc="gate3c fusion",
        file=sys.stderr,
        disable=not sys.stderr.isatty(),
    )
    for epoch in pbar:
        model.train()
        optimizer.zero_grad()
        logits = model(X_opt_tr_t, wl_t, X_sar_tr_t)
        loss = criterion(logits, y_tr_t)
        loss.backward()
        optimizer.step()
        acc = float((logits.detach().argmax(dim=1) == y_tr_t).float().mean().item())
        pbar.set_postfix(epoch=epoch, loss=f"{loss.item():.4f}", acc=f"{acc:.4f}")

    # Post-hoc temperature scaling on validation logits
    va_logits = _batched_logits(
        model,
        X_opt_va_t,
        wl_t,
        X_sar_va_t,
        torch.ones(len(y_va), dtype=torch.bool, device=device),
        torch.ones(len(y_va), dtype=torch.bool, device=device),
    )
    temp_scaler = TemperatureScaler()
    val_nll_after = temp_scaler.fit(va_logits, y_va_t)
    temperature = float(temp_scaler.temperature.item())

    # Full-modality test evaluation + ECE before/after temperature scaling
    n_te = len(y_te)
    full_opt_mask = torch.ones(n_te, dtype=torch.bool, device=device)
    full_sar_mask = torch.ones(n_te, dtype=torch.bool, device=device)
    te_logits = _batched_logits(model, X_opt_te_t, wl_t, X_sar_te_t, full_opt_mask, full_sar_mask)

    probs_before = torch.softmax(te_logits, dim=1).numpy()
    probs_after = torch.softmax(temp_scaler(te_logits), dim=1).detach().numpy()
    ece_before = expected_calibration_error(probs_before, y_te)
    ece_after = expected_calibration_error(probs_after, y_te)

    # Cloud robustness curve (optical occlusion 0% -> 100%, SAR always present)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_te)
    cloud_fractions = (0.0, 0.25, 0.5, 0.75, 1.0)
    curve: list[dict[str, float]] = []
    for frac in cloud_fractions:
        opt_mask = torch.ones(n_te, dtype=torch.bool, device=device)
        n_cloud = int(round(frac * n_te))
        if n_cloud > 0:
            opt_mask[torch.from_numpy(order[:n_cloud]).to(device)] = False
        logits_c = _batched_logits(model, X_opt_te_t, wl_t, X_sar_te_t, opt_mask, full_sar_mask)
        preds_c = logits_c.argmax(dim=1).numpy()
        oa_c = float(accuracy_score(y_te, preds_c))
        mf1_c = float(
            f1_score(y_te, preds_c, labels=list(range(7)), average="macro", zero_division=0)
        )
        curve.append({"cloud_fraction": float(frac), "oa": oa_c, "macro_f1": mf1_c})

    results_dir = Path("ai/base/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_path = results_dir / "cloud_robustness.png"
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = [pt["cloud_fraction"] * 100.0 for pt in curve]
    ax.plot(xs, [pt["oa"] for pt in curve], marker="o", label="OA")
    ax.plot(xs, [pt["macro_f1"] for pt in curve], marker="s", label="Macro-F1")
    ax.set_xlabel("Optical Cloud Occlusion (%)")
    ax.set_ylabel("Score")
    ax.set_title("Augsburg Fusion Cloud Robustness (SAR Always On)")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    ckpt_path = Path("ai/base/checkpoints/fusion_augsburg.pt")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "temperature": temperature, "seed": seed}, ckpt_path)

    payload = {
        "dataset": "augsburg",
        "device": str(device),
        "seed": seed,
        "epochs": epochs,
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "n_test": int(n_te),
        "temperature": temperature,
        "val_nll_after": val_nll_after,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "cloud_robustness_curve": curve,
        "plot": str(plot_path),
        "checkpoint": str(ckpt_path),
    }
    out_path = results_dir / "gate3c.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    saved = json.loads(out_path.read_text(encoding="utf-8"))
    print(f"temperature={saved['temperature']:.4f} | ece_before={saved['ece_before']:.6f} | ece_after={saved['ece_after']:.6f}")
    print("cloud% | test_oa  | macro_f1")
    print("-------+----------+---------")
    for pt in saved["cloud_robustness_curve"]:
        print(f"{pt['cloud_fraction']*100:5.0f}% | {pt['oa']:.6f} | {pt['macro_f1']:.6f}")
    print(f"Saved {out_path}, {plot_path}, and {ckpt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
