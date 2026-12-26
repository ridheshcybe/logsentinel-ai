"""Tests for sf.data.salinas."""

from __future__ import annotations

import numpy as np

from sf.config import Config
from sf.data.salinas import class_counts, format_class_count_table, load_salinas


def test_salinas_shapes_and_dtypes() -> None:
    X, y, coords = load_salinas(Config())
    assert X.ndim == 2
    assert X.shape[1] == 204
    assert X.dtype == np.float32
    assert y.shape == (X.shape[0],)
    assert y.dtype == np.int64
    assert coords.shape == (X.shape[0], 2)
    assert np.issubdtype(coords.dtype, np.integer)
    assert np.isfinite(X).all()


def test_salinas_class_count() -> None:
    _, y, _ = load_salinas(Config())
    counts = class_counts(y)
    print("\n" + format_class_count_table(counts))

    assert 0 not in counts
    assert int(y.min()) >= 1
    assert int(y.max()) <= 16
    assert len(counts) == 16


def test_salinas_band_mean_plausibility() -> None:
    X, _, _ = load_salinas(Config())
    band_means = X.mean(axis=0)
    band_mean_min = float(band_means.min())
    band_mean_max = float(band_means.max())
    print(
        f"\nband_mean_min={band_mean_min:.6f}, band_mean_max={band_mean_max:.6f}"
    )

    assert band_means.shape == (204,)
    assert np.isfinite(band_means).all()
    assert band_mean_max > band_mean_min
