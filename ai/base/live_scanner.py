"""Rate-limit-safe autonomous multi-API live scanner that keeps threats and discards benign items."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ai.base.mission_pipeline import analyze_osint_text, explain_what_ai_saw
from ai.base.news_archiver import DEFAULT_ARCHIVE_DIR, archive_threat_to_zip

QUEUE_PATH = Path("ai/base/results/analyst_queue.json")
MIN_INTERVAL_SEC: dict[str, float] = {
    "eonet": 30.0,
    "usgs": 30.0,
    "open_meteo": 60.0,
}
_THREAT_CATEGORIES = ("wildfire", "storm", "severe", "volcano", "flood", "earthquake", "landslide")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fetch_json(url: str, timeout: float = 3.0) -> tuple[dict[str, Any] | None, int | None]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8")), resp.status
    except urllib.error.HTTPError as exc:
        return None, exc.code
    except Exception:
        return None, None


def _is_weather_cloud_only(item: dict[str, Any], nlp: dict[str, Any] | None = None) -> bool:
    """Cloud cover and routine weather telemetry are never classified as threats."""
    eid = str(item.get("event_id", "")).lower()
    src = str(item.get("source", "")).lower()
    cat = str(item.get("category", "")).lower()
    if eid.startswith("meteo:") or src.startswith("open-meteo"):
        return True
    if cat in ("cloud occlusion", "clear weather", "weather"):
        return True
    if nlp and nlp.get("threat_category") == "weather_occlusion" and nlp.get("severity") == "LOW":
        return True
    return False


class LiveThreatScanner:
    """Polls free APIs with per-source rate limits, saves threats for analysts, discards non-threats."""

    def __init__(
        self,
        queue_path: Path = QUEUE_PATH,
        archive_dir: Path | None = None,
        news_fetcher: Callable[[str, float], bytes] | None = None,
    ) -> None:
        self.queue_path = queue_path
        self.archive_dir = archive_dir if archive_dir is not None else DEFAULT_ARCHIVE_DIR
        self.news_fetcher = news_fetcher
        self._lock = threading.Lock()
        self._last_poll: dict[str, float] = {}
        self._backoff: dict[str, float] = {k: 0.0 for k in MIN_INTERVAL_SEC}
        self._sources_status: dict[str, str] = {k: "IDLE" for k in MIN_INTERVAL_SEC}
        self.total_scanned = 0
        self.discarded_non_threats = 0
        self.environment_cloud_pct: float | None = None
        self.last_sync_at: str | None = None

    def _read_queue(self) -> list[dict[str, Any]]:
        if not self.queue_path.is_file():
            return []
        try:
            data = json.loads(self.queue_path.read_text(encoding="utf-8"))
            items = data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []
        cleaned = [x for x in items if not _is_weather_cloud_only(x, x.get("nlp"))]
        if len(cleaned) != len(items):
            self._write_queue(cleaned)
        return cleaned

    def _write_queue(self, items: list[dict[str, Any]]) -> None:
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        self.queue_path.write_text(json.dumps(items[-100:], indent=2) + "\n", encoding="utf-8")

    def _can_poll(self, source: str, now_m: float) -> bool:
        min_gap = MIN_INTERVAL_SEC.get(source, 30.0) + self._backoff.get(source, 0.0)
        last = self._last_poll.get(source, 0.0)
        return (now_m - last) >= min_gap

    def _record_status(self, source: str, code: int | None, ok: bool) -> None:
        self._last_poll[source] = time.monotonic()
        if ok:
            self._backoff[source] = 0.0
            self._sources_status[source] = "OK"
        elif code == 429:
            self._backoff[source] = min(300.0, max(30.0, self._backoff.get(source, 0.0) * 2.0))
            self._sources_status[source] = f"RATE_LIMITED (backoff {int(self._backoff[source])}s)"
        else:
            self._backoff[source] = min(120.0, self._backoff.get(source, 0.0) + 15.0)
            self._sources_status[source] = "OFFLINE_OR_SKIPPED"

    def evaluate_and_filter(
        self,
        items: list[dict[str, Any]],
        infer_fn: Callable[..., dict[str, Any]] | None = None,
    ) -> dict[str, int]:
        """Keep potential threats in Analyst Queue; immediately discard non-threats."""
        added = 0
        discarded = 0
        with self._lock:
            queue = self._read_queue()
            existing_ids = {str(x.get("event_id")) for x in queue}

            for item in items:
                self.total_scanned += 1
                eid = str(item.get("event_id", ""))
                text = f"{item.get('category', '')}: {item.get('title', '')}"
                nlp = analyze_osint_text(text)
                cat_l = str(item.get("category", "")).lower()
                mag = float(item.get("magnitude", 0.0) or 0.0)
                cloud = item.get("cloud_cover")

                # Cloud cover / routine weather is environmental telemetry, NEVER a threat.
                if _is_weather_cloud_only(item, nlp):
                    if cloud is not None:
                        self.environment_cloud_pct = float(cloud)
                    discarded += 1
                    self.discarded_non_threats += 1
                    continue

                is_threat = (
                    nlp["severity"] in ("HIGH", "MEDIUM")
                    or mag >= 4.5
                    or any(k in cat_l for k in _THREAT_CATEGORIES)
                )
                if not is_threat:
                    # Benign item: discard immediately (never saved)
                    discarded += 1
                    self.discarded_non_threats += 1
                    continue

                if eid in existing_ids:
                    continue

                opt_off = (self.environment_cloud_pct or 0.0) >= 70.0 or "smoke" in text.lower()
                infer_res = infer_fn(0, opt_occluded=opt_off, sar_occluded=False) if infer_fn else None
                narrative = explain_what_ai_saw(infer_res, nlp) if infer_res else nlp["text"]

                threat_record: dict[str, Any] = {
                    "event_id": eid,
                    "source": str(item.get("source", "live_api")),
                    "title": str(item.get("title", "Potential anomaly")),
                    "category": str(item.get("category", "Anomaly")),
                    "severity": "HIGH" if (mag >= 5.5 or nlp["severity"] == "HIGH") else "MEDIUM",
                    "lat": item.get("lat"),
                    "lon": item.get("lon"),
                    "detected_at": _utc_now(),
                    "opt_occluded": opt_off,
                    "ai_narrative": narrative,
                    "nlp": nlp,
                }
                archive_meta = archive_threat_to_zip(
                    threat_record,
                    archive_dir=self.archive_dir,
                    news_fetcher=self.news_fetcher,
                )
                threat_record.update(
                    {
                        "what_happened": archive_meta["what_happened"],
                        "news": archive_meta["news"],
                        "archive_zip": archive_meta["archive_zip"],
                        "archive_url": archive_meta["archive_url"],
                        "retain_until": archive_meta["retain_until"],
                    }
                )
                queue.append(threat_record)
                existing_ids.add(eid)
                added += 1

            if added > 0:
                self._write_queue(queue)

        return {"added": added, "discarded": discarded}

    def sync(self, infer_fn: Callable[..., dict[str, Any]] | None = None) -> dict[str, Any]:
        """Poll all due free APIs respecting rate limits, filter threats, discard benign data."""
        now_m = time.monotonic()
        collected: list[dict[str, Any]] = []

        if self._can_poll("eonet", now_m):
            raw, code = _fetch_json("https://eonet.gsfc.nasa.gov/api/v3/events?limit=6&status=open")
            if raw is not None:
                self._record_status("eonet", code, True)
                for ev in raw.get("events", [])[:6]:
                    cats = [c.get("title", "Event") for c in ev.get("categories", [])]
                    geoms = ev.get("geometry", [])
                    coords = geoms[-1].get("coordinates") if geoms else None
                    lon = float(coords[0]) if isinstance(coords, list) and len(coords) >= 2 else None
                    lat = float(coords[1]) if isinstance(coords, list) and len(coords) >= 2 else None
                    collected.append(
                        {
                            "event_id": f"eonet:{ev.get('id', '')}",
                            "source": "NASA EONET",
                            "title": str(ev.get("title", "")),
                            "category": cats[0] if cats else "Global Event",
                            "lat": lat,
                            "lon": lon,
                        }
                    )
            else:
                self._record_status("eonet", code, False)

        if self._can_poll("usgs", now_m):
            raw, code = _fetch_json("https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_hour.geojson")
            if raw is not None:
                self._record_status("usgs", code, True)
                for feat in raw.get("features", [])[:8]:
                    props = feat.get("properties", {}) or {}
                    coords = (feat.get("geometry", {}) or {}).get("coordinates") or []
                    collected.append(
                        {
                            "event_id": f"usgs:{feat.get('id', '')}",
                            "source": "USGS Seismic",
                            "title": str(props.get("title", "Seismic event")),
                            "category": "Earthquake" if float(props.get("mag") or 0) >= 4.5 else "Minor Tremor",
                            "magnitude": float(props.get("mag") or 0),
                            "lon": float(coords[0]) if len(coords) >= 2 else None,
                            "lat": float(coords[1]) if len(coords) >= 2 else None,
                        }
                    )
            else:
                self._record_status("usgs", code, False)

        if self._can_poll("open_meteo", now_m):
            raw, code = _fetch_json(
                "https://api.open-meteo.com/v1/forecast?latitude=18.52&longitude=73.85&current=cloud_cover,precipitation"
            )
            if raw is not None:
                self._record_status("open_meteo", code, True)
                cur = raw.get("current", {}) or {}
                cc = float(cur.get("cloud_cover") or 0.0)
                collected.append(
                    {
                        "event_id": f"meteo:pune:{int(time.time()) // 300}",
                        "source": "Open-Meteo Pune",
                        "title": f"Pune cloud cover {cc:.0f}%",
                        "category": "Cloud Occlusion" if cc >= 70.0 else "Clear Weather",
                        "cloud_cover": cc,
                        "lat": 18.52,
                        "lon": 73.85,
                    }
                )
            else:
                self._record_status("open_meteo", code, False)

        filt = self.evaluate_and_filter(collected, infer_fn=infer_fn)
        self.last_sync_at = _utc_now()
        state = self.get_state()
        state["last_batch"] = filt
        return state

    def dismiss(self, event_id: str) -> bool:
        """Delete a dismissed/reviewed threat item from the analyst queue."""
        with self._lock:
            queue = self._read_queue()
            new_q = [x for x in queue if str(x.get("event_id")) != str(event_id)]
            if len(new_q) == len(queue):
                return False
            self._write_queue(new_q)
            return True

    def get_state(self) -> dict[str, Any]:
        now_m = time.monotonic()
        waits = []
        for src, gap in MIN_INTERVAL_SEC.items():
            rem = (gap + self._backoff.get(src, 0.0)) - (now_m - self._last_poll.get(src, 0.0))
            waits.append(max(0.0, rem))
        with self._lock:
            queue = list(reversed(self._read_queue()))
        return {
            "queue": queue,
            "saved_count": len(queue),
            "total_scanned": self.total_scanned,
            "discarded_non_threats": self.discarded_non_threats,
            "environment_cloud_pct": self.environment_cloud_pct,
            "last_sync_at": self.last_sync_at,
            "next_allowed_sync_sec": int(round(min(waits))) if waits else 30,
            "sources_status": dict(self._sources_status),
        }
