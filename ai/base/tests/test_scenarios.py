"""Tests for injectable operational test-case scenarios API."""

from __future__ import annotations

import json
import threading
import urllib.request

from ai.base.api.server import create_server


def test_scenarios_list_and_inject() -> None:
    srv = create_server("127.0.0.1", 0)
    host, port = srv.server_address
    base = f"http://{host}:{port}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"{base}/api/scenarios", timeout=10) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert len(data["scenarios"]) == 9
            assert all("lat" in s and "lon" in s for s in data["scenarios"])

        with urllib.request.urlopen(f"{base}/api/feeds/sources", timeout=10) as resp:
            assert resp.status == 200
            feeds = json.loads(resp.read().decode("utf-8"))
            assert len(feeds["sources"]) >= 8

        req = urllib.request.Request(
            f"{base}/api/scenarios/inject",
            data=json.dumps({"scenario_id": "cloud_occlusion_sar_fallback"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            assert resp.status == 201
            out = json.loads(resp.read().decode("utf-8"))
            assert out["scenario"]["id"] == "cloud_occlusion_sar_fallback"
            assert out["inference"]["opt_occluded"] is True
            assert abs(sum(out["inference"]["probabilities"]) - 1.0) < 1e-4
            assert out["mission"]["current_stage"] == "DETECT"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)
