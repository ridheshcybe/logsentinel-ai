"""3-seed modality-dropout ablation and per-class test support/F1 on Augsburg (Error Guard E9)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from torch import nn

from ai.base.data.augsburg import load_augsburg_splits
from ai.base.device import get_device
from ai.base.models.fusion import ModalityDropoutFusion

AUGSBURG_CLASSES = (
    "Forest",
    "Residential",
    "Industrial",
    "Low Plants",
    "Allotment",
    "Commercial",
    "Water",
)


def _batched_preds(
    model: ModalityDropoutFusion,
    X_opt: torch.Tensor,
    wl_t: torch.Tensor,
    X_sar: torch.Tensor,
    opt_mask: torch.Tensor,
    sar_mask: torch.Tensor,
    batch_size: int = 2048,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, X_opt.shape[0], batch_size):
            j = i + batch_size
            logits = model(X_opt[i:j], wl_t, X_sar[i:j], opt_mask=opt_mask[i:j], sar_mask=sar_mask[i:j])
            chunks.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _eval_cloud_levels(
    model: ModalityDropoutFusion,
    X_opt_te_t: torch.Tensor,
    wl_t: torch.Tensor,
    X_sar_te_t: torch.Tensor,
    y_te: np.ndarray,
    *,
    num_classes: int = 7,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    n_te = len(y_te)
    device = X_opt_te_t.device
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_te)
    full_sar = torch.ones(n_te, dtype=torch.bool, device=device)

    out: dict[str, dict[str, float]] = {}
    for pct in (0, 50, 100):
        opt_mask = torch.ones(n_te, dtype=torch.bool, device=device)
        n_cloud = int(round((pct / 100.0) * n_te))
        if n_cloud > 0:
            opt_mask[torch.from_numpy(order[:n_cloud]).to(device)] = False
        preds = _batched_preds(model, X_opt_te_t, wl_t, X_sar_te_t, opt_mask, full_sar)
        out[f"cloud_{pct}"] = {
            "oa": float(accuracy_score(y_te, preds)),
            "macro_f1": float(
                f1_score(y_te, preds, labels=list(range(num_classes)), average="macro", zero_division=0)
            ),
        }
    return out


def _train_and_eval(
    splits,
    wl_t: torch.Tensor,
    device: torch.device,
    *,
    seed: int,
    p_drop_opt: float,
    p_drop_sar: float,
    epochs: int = 60,
) -> dict[str, dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_opt_tr = torch.from_numpy(splits.X_opt_tr).to(device)
    X_sar_tr = torch.from_numpy(splits.X_sar_tr).to(device)
    y_tr = torch.from_numpy(splits.y_tr).to(device)
    X_opt_te = torch.from_numpy(splits.X_opt_te).to(device)
    X_sar_te = torch.from_numpy(splits.X_sar_te).to(device)

    model = ModalityDropoutFusion(
        sar_channels=splits.sar_channels,
        num_classes=splits.num_classes,
        d_model=64,
        n_heads=4,
        n_layers=2,
        p_drop_opt=p_drop_opt,
        p_drop_sar=p_drop_sar,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = crit(model(X_opt_tr, wl_t, X_sar_tr), y_tr)
        loss.backward()
        opt.step()

    return _eval_cloud_levels(model, X_opt_te, wl_t, X_sar_te, splits.y_te, num_classes=splits.num_classes, seed=seed)


def _aggregate(runs: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    agg: dict[str, dict[str, float]] = {}
    for lvl in ("cloud_0", "cloud_50", "cloud_100"):
        oas = [r[lvl]["oa"] for r in runs]
        f1s = [r[lvl]["macro_f1"] for r in runs]
        agg[lvl] = {
            "oa_mean": float(np.mean(oas)),
            "oa_std": float(np.std(oas)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s)),
        }
    return agg


def main() -> int:
    device = get_device()
    splits = load_augsburg_splits(seed=42)
    wl_t = torch.from_numpy(splits.wl_norm).to(device)
    seeds = (42, 43, 44)
    epochs = 60

    with_runs = [
        _train_and_eval(splits, wl_t, device, seed=s, p_drop_opt=0.25, p_drop_sar=0.15, epochs=epochs)
        for s in seeds
    ]
    without_runs = [
        _train_and_eval(splits, wl_t, device, seed=s, p_drop_opt=0.0, p_drop_sar=0.0, epochs=epochs)
        for s in seeds
    ]

    with_agg = _aggregate(with_runs)
    without_agg = _aggregate(without_runs)

    # Per-class test support & F1 for saved fusion_augsburg.pt (Error Guard E9)
    ckpt = torch.load("ai/base/checkpoints/fusion_augsburg.pt", map_location=device)
    saved_model = ModalityDropoutFusion(
        sar_channels=splits.sar_channels,
        num_classes=splits.num_classes,
        d_model=64,
        n_heads=4,
        n_layers=2,
    ).to(device)
    saved_model.load_state_dict(ckpt["model"])
    n_te = len(splits.y_te)
    ones = torch.ones(n_te, dtype=torch.bool, device=device)
    preds = _batched_preds(
        saved_model,
        torch.from_numpy(splits.X_opt_te).to(device),
        wl_t,
        torch.from_numpy(splits.X_sar_te).to(device),
        ones,
        ones,
    )
    prec, rec, f1, sup = precision_recall_fscore_support(
        splits.y_te, preds, labels=list(range(splits.num_classes)), zero_division=0
    )
    per_class = []
    for i in range(splits.num_classes):
        per_class.append(
            {
                "class_id": i + 1,
                "name": AUGSBURG_CLASSES[i],
                "support": int(sup[i]),
                "thin": bool(int(sup[i]) < 500),
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
            }
        )

    payload = {
        "dataset": "augsburg",
        "device": str(device),
        "seeds": list(seeds),
        "epochs": epochs,
        "with_modality_dropout": with_agg,
        "without_modality_dropout": without_agg,
        "cloud_100_oa_gain": float(with_agg["cloud_100"]["oa_mean"] - without_agg["cloud_100"]["oa_mean"]),
        "per_class": per_class,
    }
    out_path = Path("ai/base/results/ablation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"ablation (3 seeds) | with_drop 0/50/100% OA: "
        f"{with_agg['cloud_0']['oa_mean']:.4f}/{with_agg['cloud_50']['oa_mean']:.4f}/{with_agg['cloud_100']['oa_mean']:.4f} | "
        f"no_drop 0/50/100% OA: "
        f"{without_agg['cloud_0']['oa_mean']:.4f}/{without_agg['cloud_50']['oa_mean']:.4f}/{without_agg['cloud_100']['oa_mean']:.4f} | "
        f"gain@100%={payload['cloud_100_oa_gain']:+.4f}"
    )
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
