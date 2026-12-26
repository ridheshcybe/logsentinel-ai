"""Gate 3a T2: Augsburg SAR co-registration check and SAR-only RBF-SVM baseline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC
from tqdm import tqdm

from ai.base.data.sar import check_coregistration, linear_to_db, standardize_sar_db


def main() -> int:
    data_dir = Path("ai/base/data/raw/augsburg/Augsburg")
    sar = np.asarray(sio.loadmat(data_dir / "augsburg_sar.mat")["augsburg_sar"], dtype=np.float32)
    hsi = np.asarray(sio.loadmat(data_dir / "augsburg_hsi.mat")["augsburg_hsi"], dtype=np.float32)
    gt = np.asarray(sio.loadmat(data_dir / "augsburg_gt.mat")["augsburg_gt"], dtype=np.int64)
    idx_mat = sio.loadmat(data_dir / "augsburg_index.mat")
    tr_coords = np.asarray(idx_mat["augsburg_train"], dtype=np.int64)
    te_coords = np.asarray(idx_mat["augsburg_test"], dtype=np.int64)

    # Co-registration check on mean magnitude SAR vs mean HSI reflectance
    sar_mag = np.abs(sar).mean(axis=2)
    opt_mag = hsi.mean(axis=2)
    coreg = check_coregistration(sar_mag, opt_mag, max_shift_px=1.0)

    # Convert SAR magnitude to dB and standardize using TRAIN stats only
    sar_db = linear_to_db(np.abs(sar), eps=1e-6, clip_min=-30.0, clip_max=35.0)

    X_tr_raw = sar_db[tr_coords[:, 0], tr_coords[:, 1]]
    y_tr = gt[tr_coords[:, 0], tr_coords[:, 1]]
    X_te_raw = sar_db[te_coords[:, 0], te_coords[:, 1]]
    y_te = gt[te_coords[:, 0], te_coords[:, 1]]

    # Filter out any background (0) labels just in case
    tr_ok = y_tr > 0
    te_ok = y_te > 0
    X_tr_raw, y_tr = X_tr_raw[tr_ok], y_tr[tr_ok]
    X_te_raw, y_te = X_te_raw[te_ok], y_te[te_ok]

    X_tr, X_te = standardize_sar_db(X_tr_raw, X_te_raw)

    with tqdm(
        total=2,
        desc="gate3a SAR SVC",
        file=sys.stderr,
        disable=not sys.stderr.isatty(),
    ) as pbar:
        clf = SVC(kernel="rbf", random_state=42)
        clf.fit(X_tr, y_tr)
        pbar.update(1)
        y_tr_pred = clf.predict(X_tr)
        y_te_pred = clf.predict(X_te)
        pbar.update(1)

    labels = list(range(1, 8))
    train_oa = float(accuracy_score(y_tr, y_tr_pred))
    test_oa = float(accuracy_score(y_te, y_te_pred))
    test_macro_f1 = float(
        f1_score(y_te, y_te_pred, labels=labels, average="macro", zero_division=0)
    )

    out_path = Path("ai/base/results/gate3a.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "augsburg",
        "seed": 42,
        "sar_shape": [int(x) for x in sar.shape],
        "hsi_shape": [int(x) for x in hsi.shape],
        "num_classes": 7,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "coregistration": coreg,
        "sar_train_oa": train_oa,
        "sar_test_oa": test_oa,
        "sar_test_macro_f1": test_macro_f1,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    saved = json.loads(out_path.read_text(encoding="utf-8"))
    print(f"dataset={saved['dataset']} | n_train={saved['n_train']} | n_test={saved['n_test']}")
    print(
        f"coregistration: passed={saved['coregistration']['passed']} "
        f"(dy={saved['coregistration']['dy']}, dx={saved['coregistration']['dx']}, "
        f"shift_px={saved['coregistration']['shift_px']:.4f})"
    )
    print(
        f"sar_train_oa={saved['sar_train_oa']:.6f} | "
        f"sar_test_oa={saved['sar_test_oa']:.6f} | "
        f"sar_test_macro_f1={saved['sar_test_macro_f1']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
