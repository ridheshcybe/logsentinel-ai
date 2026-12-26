"""Shared Augsburg SAR+HSI data loader and deterministic train/val/test preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from ai.base.data.sar import linear_to_db, standardize_sar_db
from ai.base.data.wavelengths import normalize_wavelengths

DEFAULT_AUGSBURG_DIR = Path("ai/base/data/raw/augsburg/Augsburg")


@dataclass(frozen=True)
class AugsburgSplits:
    X_opt_tr: np.ndarray
    X_opt_va: np.ndarray
    X_opt_te: np.ndarray
    X_sar_tr: np.ndarray
    X_sar_va: np.ndarray
    X_sar_te: np.ndarray
    y_tr: np.ndarray
    y_va: np.ndarray
    y_te: np.ndarray
    wl_norm: np.ndarray
    sar_channels: int
    num_classes: int


def load_augsburg_splits(
    seed: int = 42,
    data_dir: Path = DEFAULT_AUGSBURG_DIR,
) -> AugsburgSplits:
    """Load pre-aligned Augsburg SAR+HSI benchmark with train-subsplit-only scaling."""
    hsi = np.asarray(sio.loadmat(data_dir / "augsburg_hsi.mat")["augsburg_hsi"], dtype=np.float32)
    sar = np.asarray(sio.loadmat(data_dir / "augsburg_sar.mat")["augsburg_sar"], dtype=np.float32)
    gt = np.asarray(sio.loadmat(data_dir / "augsburg_gt.mat")["augsburg_gt"], dtype=np.int64)
    idx_mat = sio.loadmat(data_dir / "augsburg_index.mat")
    tr_coords = np.asarray(idx_mat["augsburg_train"], dtype=np.int64)
    te_coords = np.asarray(idx_mat["augsburg_test"], dtype=np.int64)

    sar_db = linear_to_db(np.abs(sar), eps=1e-6, clip_min=-30.0, clip_max=35.0)
    X_tr_opt_all = hsi[tr_coords[:, 0], tr_coords[:, 1]]
    X_tr_sar_all = sar_db[tr_coords[:, 0], tr_coords[:, 1]]
    y_tr_all = (gt[tr_coords[:, 0], tr_coords[:, 1]] - 1).astype(np.int64, copy=False)

    X_te_opt = hsi[te_coords[:, 0], te_coords[:, 1]]
    X_te_sar = sar_db[te_coords[:, 0], te_coords[:, 1]]
    y_te = (gt[te_coords[:, 0], te_coords[:, 1]] - 1).astype(np.int64, copy=False)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    sub_tr, sub_va = next(splitter.split(X_tr_opt_all, y_tr_all))

    opt_scaler = StandardScaler()
    X_opt_tr = opt_scaler.fit_transform(X_tr_opt_all[sub_tr]).astype(np.float32, copy=False)
    X_opt_va = opt_scaler.transform(X_tr_opt_all[sub_va]).astype(np.float32, copy=False)
    X_opt_te = opt_scaler.transform(X_te_opt).astype(np.float32, copy=False)

    X_sar_tr, X_sar_va = standardize_sar_db(X_tr_sar_all[sub_tr], X_tr_sar_all[sub_va])
    _, X_sar_te = standardize_sar_db(X_tr_sar_all[sub_tr], X_te_sar)

    wl_norm = normalize_wavelengths(np.linspace(400.0, 2500.0, hsi.shape[2], dtype=np.float32))
    return AugsburgSplits(
        X_opt_tr=X_opt_tr,
        X_opt_va=X_opt_va,
        X_opt_te=X_opt_te,
        X_sar_tr=X_sar_tr,
        X_sar_va=X_sar_va,
        X_sar_te=X_sar_te,
        y_tr=y_tr_all[sub_tr].astype(np.int64, copy=False),
        y_va=y_tr_all[sub_va].astype(np.int64, copy=False),
        y_te=y_te,
        wl_norm=wl_norm,
        sar_channels=int(sar.shape[2]),
        num_classes=7,
    )
