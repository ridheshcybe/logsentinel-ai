"""Headless one-shot cloud scanner for 24/7 GitHub Actions (zero SSH, zero credit card).

Runs LiveThreatScanner across connected free public APIs, excludes cloud cover as a threat,
correlates potential threats with public news (Google News RSS + GDELT fallback), and writes
95-day retained ZIP evidence bundles under ai/base/results/threat_archives/.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ai.base.live_scanner import LiveThreatScanner
from ai.base.news_archiver import DEFAULT_ARCHIVE_DIR, list_threat_archives


def _optional_infer_fn():
    """Return real Augsburg fusion inference function when local data + checkpoint exist."""
    ckpt = Path("ai/base/checkpoints/fusion_augsburg.pt")
    raw_dir = Path("ai/base/data/raw/augsburg/Augsburg")
    if not (ckpt.is_file() and raw_dir.is_dir()):
        return None
    try:
        from ai.base.api.server import _ENGINE

        return _ENGINE.infer
    except Exception:
        return None


def main() -> int:
    os.environ.setdefault("SF_RETENTION_DAYS", "95")
    scanner = LiveThreatScanner(archive_dir=DEFAULT_ARCHIVE_DIR)
    infer_fn = _optional_infer_fn()
    mode = "with_fusion_checkpoint" if infer_fn is not None else "headless_news_and_nlp"

    state = scanner.sync(infer_fn=infer_fn)
    archives = list_threat_archives(DEFAULT_ARCHIVE_DIR)

    summary = {
        "mode": mode,
        "total_scanned": state["total_scanned"],
        "saved_threats": state["saved_count"],
        "discarded_non_threats": state["discarded_non_threats"],
        "environment_cloud_pct": state["environment_cloud_pct"],
        "archive_count": len(archives),
        "sources_status": state["sources_status"],
        "last_batch": state.get("last_batch", {}),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
