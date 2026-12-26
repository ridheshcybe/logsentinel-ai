"""T2 tests verifying ai/base/results/baseline.json."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def test_baseline_json_valid() -> None:
    path = Path("ai/base/results/baseline.json")
    assert path.is_file(), "Expected ai/base/results/baseline.json to exist"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["labels"] == list(range(1, 17))
    assert 0.0 <= data["train_oa"] <= 1.0
    assert 0.0 <= data["test_oa"] <= 1.0
    assert 0.0 <= data["test_macro_f1"] <= 1.0

    cm = np.asarray(data["confusion_matrix"])
    assert cm.shape == (16, 16)
    assert int(cm.sum()) == data["n_test"]
