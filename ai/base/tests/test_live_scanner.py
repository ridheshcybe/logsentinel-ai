"""Tests for LiveThreatScanner threat filtering, cloud-cover exclusion, ZIP archiving, and API."""

from __future__ import annotations

import json
import threading
import urllib.request
import zipfile
from pathlib import Path

from ai.base.api.server import create_server
from ai.base.live_scanner import LiveThreatScanner

_MOCK_RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <item>
    <title>M 5.4 Earthquake felt across region</title>
    <link>https://example.com/eq</link>
    <pubDate>Sat, 26 Dec 2026 12:00:00 GMT</pubDate>
    <source url="https://example.com">Example News</source>
  </item>
</channel></rss>"""


def test_scanner_keeps_threats_and_discards_cloud_and_benign(tmp_path: Path) -> None:
    archive_dir = tmp_path / "archives"
    sc = LiveThreatScanner(
        queue_path=tmp_path / "queue.json",
        archive_dir=archive_dir,
        news_fetcher=lambda _url, _to: _MOCK_RSS,
    )
    items = [
        {"event_id": "t1", "source": "USGS", "title": "M 5.4 Earthquake near ridge", "category": "Earthquake", "magnitude": 5.4},
        {"event_id": "meteo:pune:1", "source": "Open-Meteo Pune", "title": "Pune cloud cover 98%", "category": "Cloud Occlusion", "cloud_cover": 98.0},
        {"event_id": "b1", "source": "Open-Meteo", "title": "Clear sky 5%", "category": "Clear Weather", "cloud_cover": 5.0},
    ]
    res = sc.evaluate_and_filter(items, infer_fn=None)
    assert res["added"] == 1
    assert res["discarded"] == 2
    state = sc.get_state()
    assert state["saved_count"] == 1
    assert state["discarded_non_threats"] == 2
    assert state["environment_cloud_pct"] == 5.0
    threat = state["queue"][0]
    assert threat["event_id"] == "t1"
    assert len(threat["news"]["articles"]) == 1
    zip_path = archive_dir / threat["archive_zip"]
    assert zip_path.is_file() and zipfile.is_zipfile(zip_path)

    assert sc.dismiss("t1") is True
    assert sc.get_state()["saved_count"] == 0


def test_scanner_api_endpoints() -> None:
    srv = create_server("127.0.0.1", 0)
    host, port = srv.server_address
    base = f"http://{host}:{port}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"{base}/api/scanner/queue", timeout=10) as resp:
            assert resp.status == 200
            st = json.loads(resp.read().decode("utf-8"))
            assert "saved_count" in st and "discarded_non_threats" in st
            assert "environment_cloud_pct" in st

        with urllib.request.urlopen(f"{base}/api/archives", timeout=10) as resp:
            assert resp.status == 200
            arch = json.loads(resp.read().decode("utf-8"))
            assert arch["retention_days"] >= 90
            assert isinstance(arch["archives"], list)
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)
