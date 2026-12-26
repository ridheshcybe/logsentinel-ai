"""Ship tests for the real SentinelFusion HTTP API and console."""

from __future__ import annotations

import json
import threading
import urllib.request

from ai.base.api.server import create_server


def test_api_endpoints_and_live_inference() -> None:
    server = create_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/") as r:
            assert r.status == 200
            assert b"SentinelFusion" in r.read()

        with urllib.request.urlopen(f"{base}/api/health") as r:
            health = json.loads(r.read().decode("utf-8"))
            assert health["status"] == "ok"

        with urllib.request.urlopen(f"{base}/api/results") as r:
            results = json.loads(r.read().decode("utf-8"))
            for key in ("gate0", "gate1", "gate3a", "gate3c"):
                assert key in results
            assert results["gate0"]["all_passed"] is True

        with urllib.request.urlopen(f"{base}/api/plot/cloud_robustness.png") as r:
            assert r.status == 200
            assert len(r.read()) > 1000

        with urllib.request.urlopen(f"{base}/api/pune") as r:
            pune = json.loads(r.read().decode("utf-8"))
            assert pune["spectral_mapping"]["measured_count"] == 4
            assert pune["spectral_mapping"]["imputed_count"] == 200
            ingested = [a for a in pune["aois"] if a["status"] == "ingested"]
            if ingested:
                aoi_id = ingested[0]["aoi_id"]
                with urllib.request.urlopen(f"{base}/api/pune/{aoi_id}/overlay.png") as pr:
                    assert pr.status == 200
                    assert len(pr.read()) > 500

        req = urllib.request.Request(
            f"{base}/api/infer",
            data=json.dumps({"pixel_idx": 0, "opt_occluded": True, "sar_occluded": False}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            pred = json.loads(r.read().decode("utf-8"))
            assert 1 <= pred["pred_class"] <= 7
            assert 1 <= pred["true_class"] <= 7
            assert len(pred["probabilities"]) == 7
            assert abs(sum(pred["probabilities"]) - 1.0) < 1e-4
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
