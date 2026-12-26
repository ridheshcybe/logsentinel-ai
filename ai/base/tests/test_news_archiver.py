"""Unit tests for news correlator and 95-day ZIP threat archiver."""

from __future__ import annotations

import os
import time
import zipfile
from pathlib import Path

from ai.base.news_archiver import archive_threat_to_zip, list_threat_archives, prune_expired_archives

_SAMPLE_RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <item>
    <title>Wildfire breaks out near ridge</title>
    <link>https://example.org/wildfire</link>
    <pubDate>Sat, 26 Dec 2026 11:00:00 GMT</pubDate>
    <source url="https://example.org">Global Press</source>
  </item>
</channel></rss>"""


def test_archive_threat_to_zip_and_retention(tmp_path: Path) -> None:
    meta = archive_threat_to_zip(
        {
            "event_id": "eonet:WF99",
            "source": "NASA EONET",
            "title": "Wildfire near ridge",
            "category": "Wildfires",
            "severity": "HIGH",
            "lat": 18.5,
            "lon": 73.8,
            "opt_occluded": True,
            "ai_narrative": "SAR fallback active.",
        },
        archive_dir=tmp_path,
        retention_days=95,
        news_fetcher=lambda _u, _t: _SAMPLE_RSS,
    )
    assert meta["retention_days"] == 95
    assert len(meta["news"]["articles"]) == 1
    assert "Wildfire breaks out near ridge" in meta["what_happened"]

    zp = tmp_path / meta["archive_zip"]
    assert zp.is_file() and zipfile.is_zipfile(zp)
    with zipfile.ZipFile(zp, "r") as zf:
        names = set(zf.namelist())
        assert {"incident_report.json", "news_articles.json", "what_happened.md"} <= names

    # Create a fake 100-day-old ZIP and confirm prune removes only the expired file
    old_zip = tmp_path / "threat_old_20260101T000000Z.zip"
    old_zip.write_bytes(zp.read_bytes())
    old_ts = time.time() - (100 * 86400)
    os.utime(old_zip, (old_ts, old_ts))

    deleted = prune_expired_archives(tmp_path, retention_days=95)
    assert deleted == 1
    assert not old_zip.exists()
    assert zp.exists()

    listed = list_threat_archives(tmp_path, retention_days=95)
    assert len(listed) == 1
    assert listed[0]["filename"] == meta["archive_zip"]
