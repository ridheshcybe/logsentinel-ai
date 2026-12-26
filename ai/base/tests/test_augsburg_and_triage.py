"""Tests for shared Augsburg loader, offline NLP, 5-stage missions, triage, and audit log."""

from __future__ import annotations

import json
import threading
import urllib.request

import numpy as np

from ai.base.api.server import create_server
from ai.base.data.augsburg import load_augsburg_splits
from ai.base.mission_pipeline import analyze_osint_text, explain_what_ai_saw


def test_load_augsburg_splits_clean() -> None:
    splits = load_augsburg_splits(seed=42)
    assert splits.X_opt_tr.shape[0] == splits.X_sar_tr.shape[0] == splits.y_tr.shape[0]
    assert splits.X_opt_te.shape[0] == splits.X_sar_te.shape[0] == splits.y_te.shape[0]
    assert np.isfinite(splits.X_opt_tr).all()
    assert np.isfinite(splits.X_sar_tr).all()
    assert splits.num_classes == 7


def test_analyze_osint_text() -> None:
    res = analyze_osint_text("Hostile convoy movement near Khadakwasla dam under cloud cover")
    assert res["threat_category"] in ("armor/convoy", "infrastructure_change", "weather_occlusion", "general_recon", "air_activity")
    assert res["severity"] == "HIGH"
    assert res["aoi_hint"] == "pune_khadakwasla"
    assert "not classified OSINT" in res["caveat"]


def _post(url: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_triage_mission_and_audit_endpoints() -> None:
    srv = create_server("127.0.0.1", 0)
    host, port = srv.server_address
    base = f"http://{host}:{port}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        s, inf = _post(f"{base}/api/infer", {"pixel_idx": 0, "opt_occluded": False, "sar_occluded": False})
        assert s == 200
        assert inf["triage_action"] in ("ACCEPT", "ESCALATE", "REJECT")
        assert isinstance(inf["conformal_set"], list) and len(inf["conformal_set"]) >= 1
        assert "optical" in inf["attention"] and "sar" in inf["attention"]
        assert inf["latency_ms"] >= 0.0

        s_m, mission = _post(
            f"{base}/api/missions",
            {"osint_text": "UAV near Lohegaon airbase runway", "pixel_idx": 0, "opt_occluded": True},
        )
        assert s_m == 201
        mid = mission["mission_id"]
        assert mission["current_stage"] == "DETECT"

        s_a, adv = _post(f"{base}/api/missions/advance", {"mission_id": mid})
        assert s_a == 200
        assert adv["current_stage"] == "PLAN"

        with urllib.request.urlopen(f"{base}/api/audit", timeout=10) as resp:
            audit = json.loads(resp.read().decode("utf-8"))
            assert len(audit["entries"]) >= 1
            assert isinstance(audit["entries"][0].get("correct"), bool)

        assert "ai_narrative" in inf and len(inf["ai_narrative"]) > 10
        assert len(explain_what_ai_saw(inf)) > 10

        with urllib.request.urlopen(f"{base}/api/global/feed", timeout=10) as resp:
            feed = json.loads(resp.read().decode("utf-8"))
            assert "events" in feed and isinstance(feed["events"], list)
            assert feed["scan_interval_sec"] == 60

        s_q1, a1 = _post(f"{base}/api/nlp/ask", {"question": "What is the latency and accuracy?"})
        assert s_q1 == 200 and "latency_ondevice" in a1["matched_domains"] and len(a1["sources"]) >= 1

        s_q2, a2 = _post(f"{base}/api/nlp/ask", {"question": "Why did calibration degrade?"})
        assert s_q2 == 200 and "exchangeability" in a2["answer"].lower()

        s_q3, a3 = _post(f"{base}/api/nlp/ask", {"question": "What does the AI see on pixel 0 under cloud?"})
        assert s_q3 == 200 and a3["live_inference"] is not None and a3["live_inference"]["opt_occluded"] is True

        s_q4, a4 = _post(f"{base}/api/nlp/ask", {"question": "How many predictions were correct?"})
        assert s_q4 == 200 and "audit" in a4["matched_domains"]
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)
