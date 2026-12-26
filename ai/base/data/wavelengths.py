"""AVIRIS center wavelength tables (nm) for Salinas (204) and Indian Pines (200)."""

from __future__ import annotations

import numpy as np


def _build_salinas_wavelengths_nm() -> np.ndarray:
    """224-band AVIRIS (400-2500 nm) minus 20 water-absorption bands [108..112, 154..167, 224]."""
    all_bands = np.linspace(400.0, 2500.0, 224, dtype=np.float32)
    drop_1idx = list(range(108, 113)) + list(range(154, 168)) + [224]
    keep_mask = np.ones(224, dtype=bool)
    keep_mask[[b - 1 for b in drop_1idx]] = False
    wl = all_bands[keep_mask]
    assert wl.shape == (204,), f"Expected 204 Salinas bands, got {wl.shape}"
    return wl


def _build_indian_pines_wavelengths_nm() -> np.ndarray:
    """220-band AVIRIS (400-2500 nm) minus 20 water-absorption bands [104..108, 150..163, 220]."""
    all_bands = np.linspace(400.0, 2500.0, 220, dtype=np.float32)
    drop_1idx = list(range(104, 109)) + list(range(150, 164)) + [220]
    keep_mask = np.ones(220, dtype=bool)
    keep_mask[[b - 1 for b in drop_1idx]] = False
    wl = all_bands[keep_mask]
    assert wl.shape == (200,), f"Expected 200 Indian Pines bands, got {wl.shape}"
    return wl


SALINAS_WAVELENGTHS_NM: np.ndarray = _build_salinas_wavelengths_nm()
INDIAN_PINES_WAVELENGTHS_NM: np.ndarray = _build_indian_pines_wavelengths_nm()


def normalize_wavelengths(
    wl_nm: np.ndarray,
    *,
    wl_min: float = 400.0,
    wl_max: float = 2500.0,
) -> np.ndarray:
    """Map wavelengths in nm linearly to float32 in [0.0, 1.0]."""
    wl = np.asarray(wl_nm, dtype=np.float32)
    return (wl - np.float32(wl_min)) / np.float32(wl_max - wl_min)
