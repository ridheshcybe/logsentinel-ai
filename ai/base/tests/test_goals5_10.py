"""Smoke tests verifying Goals 5-10 JSON deliverables and /api/change/<aoi> endpoint."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from ai.base.api.server import create_server

RESULTS = Path("ai/base/results")


def test_goals_5_to_10_results_exist_and_valid() -> None:
    expected = (
        "change.json",
        "fewshot.json",
        "text_fusion.json",
        "conformal.json",
        "ondevice.json",
        "attribution.json",
    )
    for fname in expected:
        p = RESULTS / fname
        assert p.is_file(), f"Missing {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0


def test_api_change_endpoint() -> None:
    srv = create_server("127.0.0.1", 0)
    host, port = srv.server_address
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/change/pune_khadakwasla", timeout=10) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["requested_aoi"] == "pune_khadakwasla"
            assert payload["label"] == "candidate"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)
