"""Public news correlator, 'what happened' summarizer, and 95-day (3+ month) ZIP threat archiver."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

DEFAULT_ARCHIVE_DIR = Path(os.environ.get("SF_ARCHIVE_DIR", "ai/base/results/threat_archives"))
DEFAULT_RETENTION_DAYS = max(90, int(os.environ.get("SF_RETENTION_DAYS", "95")))

_NEWS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_NEWS_CACHE_TTL_SEC = 120.0


def _utc_now_dt() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(dt: datetime | None = None) -> str:
    return (dt or _utc_now_dt()).isoformat(timespec="seconds")


def _default_fetch_bytes(url: str, timeout: float = 3.5) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "SentinelFusion/2.0 (Public Research)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _clean_query(title: str, category: str = "") -> str:
    combined = f"{title} {category}".strip()
    cleaned = re.sub(r"[^A-Za-z0-9\s\.\-]", " ", combined)
    tokens = [t for t in cleaned.split() if len(t) > 1][:10]
    return " ".join(tokens) or "global incident"


def _parse_google_news_rss(xml_bytes: bytes, max_articles: int = 5) -> list[dict[str, str]]:
    articles: list[dict[str, str]] = []
    root = ET.fromstring(xml_bytes)
    for item in root.findall("./channel/item")[:max_articles]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        src_el = item.find("source")
        source = (src_el.text or "").strip() if src_el is not None else "Google News RSS"
        if title:
            articles.append(
                {
                    "title": title,
                    "url": link,
                    "published_at": pub_date,
                    "source": source or "Google News RSS",
                }
            )
    return articles


def _parse_gdelt_json(raw_bytes: bytes, max_articles: int = 5) -> list[dict[str, str]]:
    data = json.loads(raw_bytes.decode("utf-8"))
    articles: list[dict[str, str]] = []
    for art in (data.get("articles") or [])[:max_articles]:
        title = str(art.get("title") or "").strip()
        if title:
            articles.append(
                {
                    "title": title,
                    "url": str(art.get("url") or "").strip(),
                    "published_at": str(art.get("seendate") or "").strip(),
                    "source": str(art.get("domain") or "GDELT").strip(),
                }
            )
    return articles


def search_news_for_threat(
    title: str,
    category: str = "",
    *,
    max_articles: int = 5,
    timeout: float = 3.5,
    fetcher: Callable[[str, float], bytes] | None = None,
) -> dict[str, Any]:
    """Search keyless public news feeds for context on a detected threat. Never fabricates articles."""
    query = _clean_query(title, category)
    now_m = time.monotonic()
    if fetcher is None and query in _NEWS_CACHE:
        ts, cached = _NEWS_CACHE[query]
        if (now_m - ts) < _NEWS_CACHE_TTL_SEC:
            return cached

    fetch = fetcher or _default_fetch_bytes
    encoded = urllib.parse.quote_plus(query)
    articles: list[dict[str, str]] = []
    provider = "none"
    status = "no_live_matches_or_offline"

    rss_url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"
    try:
        xml_bytes = fetch(rss_url, timeout)
        articles = _parse_google_news_rss(xml_bytes, max_articles=max_articles)
        if articles:
            provider = "Google News RSS"
            status = "ok"
    except Exception:
        articles = []

    if not articles and fetcher is None:
        gdelt_url = (
            f"https://api.gdeltproject.org/api/v2/doc/doc?"
            f"query={encoded}&mode=ArtList&maxrecords={int(max_articles)}&format=json"
        )
        try:
            raw_bytes = fetch(gdelt_url, timeout)
            articles = _parse_gdelt_json(raw_bytes, max_articles=max_articles)
            if articles:
                provider = "GDELT 2.0 Doc API"
                status = "ok"
        except Exception:
            articles = []

    result = {
        "query": query,
        "provider": provider,
        "status": status,
        "fetched_at": _utc_iso(),
        "articles": articles,
    }
    if fetcher is None:
        _NEWS_CACHE[query] = (now_m, result)
    return result


def summarize_what_happened(threat: dict[str, Any], news_data: dict[str, Any]) -> str:
    """Build a concise, factual summary of what happened and any correlated public news."""
    title = str(threat.get("title") or "Potential threat")
    cat = str(threat.get("category") or "Anomaly")
    src = str(threat.get("source") or "Sensor feed")
    lat = threat.get("lat")
    lon = threat.get("lon")
    loc = f" at {lat:.2f}°, {lon:.2f}°" if isinstance(lat, (int, float)) and isinstance(lon, (int, float)) else ""
    posture = "SAR fallback active (optical occluded)" if threat.get("opt_occluded") else "Dual EO+SAR active"

    articles = news_data.get("articles") or []
    if articles:
        top = articles[0]
        news_line = (
            f"Correlated {len(articles)} public news report(s) via {news_data.get('provider', 'public RSS')}; "
            f"top headline: \"{top.get('title', '')}\" ({top.get('source', 'press')})."
        )
    else:
        news_line = "No matching public news report found yet (queued offline or awaiting press coverage)."

    return f"Detected {cat}: {title} ({src}{loc}). Sensor posture: {posture}. {news_line}"


def _sign(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _sigv4_key(secret_key: str, date_stamp: str, region: str, service: str) -> bytes:
    k_date = _sign(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _sign(k_date, region)
    k_service = _sign(k_region, service)
    return _sign(k_service, "aws4_request")


def sync_zip_to_s3_compatible(zip_path: Path) -> dict[str, Any]:
    """Optionally upload ZIP to S3-compatible object storage (e.g. Cloudflare R2 free 10 GB tier)."""
    endpoint = os.environ.get("SF_S3_ENDPOINT", "").strip().rstrip("/")
    bucket = os.environ.get("SF_S3_BUCKET", "").strip()
    access_key = os.environ.get("SF_S3_ACCESS_KEY", "").strip()
    secret_key = os.environ.get("SF_S3_SECRET_KEY", "").strip()
    region = os.environ.get("SF_S3_REGION", "auto").strip() or "auto"

    if not (endpoint and bucket and access_key and secret_key):
        return {"uploaded": False, "mode": "local_disk_only"}

    key = f"threat_archives/{zip_path.name}"
    body = zip_path.read_bytes()
    payload_hash = hashlib.sha256(body).hexdigest()
    parsed = urllib.parse.urlparse(endpoint)
    host = parsed.netloc
    canonical_uri = f"/{bucket}/{key}"
    url = f"{endpoint}{canonical_uri}"

    now = _utc_now_dt()
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")
    canonical_headers = (
        f"content-type:application/zip\n"
        f"host:{host}\n"
        f"x-amz-content-sha256:{payload_hash}\n"
        f"x-amz-date:{amz_date}\n"
    )
    signed_headers = "content-type;host;x-amz-content-sha256;x-amz-date"
    canonical_request = f"PUT\n{canonical_uri}\n\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
    scope = f"{date_stamp}/{region}/s3/aws4_request"
    string_to_sign = f"AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{hashlib.sha256(canonical_request.encode('utf-8')).hexdigest()}"
    signing_key = _sigv4_key(secret_key, date_stamp, region, "s3")
    signature = hmac.new(signing_key, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    auth_header = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )

    req = urllib.request.Request(
        url,
        data=body,
        method="PUT",
        headers={
            "Content-Type": "application/zip",
            "x-amz-date": amz_date,
            "x-amz-content-sha256": payload_hash,
            "Authorization": auth_header,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return {"uploaded": 200 <= resp.status < 300, "status": resp.status, "key": key, "endpoint": endpoint}
    except Exception as exc:
        return {"uploaded": False, "error": str(exc), "key": key, "endpoint": endpoint}


def prune_expired_archives(
    archive_dir: Path = DEFAULT_ARCHIVE_DIR,
    retention_days: int = DEFAULT_RETENTION_DAYS,
) -> int:
    """Delete threat_*.zip files older than retention_days (minimum 90 days / 3 months)."""
    eff_days = max(90, int(retention_days))
    if not archive_dir.is_dir():
        return 0
    cutoff = time.time() - (eff_days * 86400.0)
    deleted = 0
    for p in archive_dir.glob("threat_*.zip"):
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
                deleted += 1
        except OSError:
            continue
    return deleted


def _safe_slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    return (slug[:40] or "event")


def archive_threat_to_zip(
    threat: dict[str, Any],
    *,
    archive_dir: Path = DEFAULT_ARCHIVE_DIR,
    retention_days: int = DEFAULT_RETENTION_DAYS,
    news_fetcher: Callable[[str, float], bytes] | None = None,
) -> dict[str, Any]:
    """Correlate threat with public news, write a ZIP evidence bundle, enforce 95-day retention."""
    eff_days = max(90, int(retention_days))
    news_data = search_news_for_threat(
        str(threat.get("title") or ""),
        str(threat.get("category") or ""),
        fetcher=news_fetcher,
    )
    what_happened = summarize_what_happened(threat, news_data)

    now = _utc_now_dt()
    retain_until = _utc_iso(now + timedelta(days=eff_days))
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    slug = _safe_slug(str(threat.get("event_id") or threat.get("title") or "event"))
    zip_name = f"threat_{slug}_{stamp}.zip"
    archive_dir.mkdir(parents=True, exist_ok=True)
    zip_path = archive_dir / zip_name

    incident_payload = {
        **threat,
        "what_happened": what_happened,
        "archived_at": _utc_iso(now),
        "retain_until": retain_until,
        "retention_days": eff_days,
    }
    md_lines = [
        f"# Threat Evidence Bundle — {threat.get('title', 'Incident')}",
        "",
        f"- **Event ID:** `{threat.get('event_id', '')}`",
        f"- **Source:** {threat.get('source', '')}",
        f"- **Category / Severity:** {threat.get('category', '')} / {threat.get('severity', '')}",
        f"- **Coordinates:** {threat.get('lat')}, {threat.get('lon')}",
        f"- **Archived At (UTC):** {_utc_iso(now)}",
        f"- **Retain Until (UTC, {eff_days} days):** {retain_until}",
        "",
        "## What Happened",
        what_happened,
        "",
        "## AI Analysis",
        str(threat.get("ai_narrative") or "No model narrative attached."),
        "",
        "## Correlated Public News",
    ]
    articles = news_data.get("articles") or []
    if articles:
        for art in articles:
            md_lines.append(f"- [{art.get('title', 'Headline')}]({art.get('url', '')}) — {art.get('source', '')} ({art.get('published_at', '')})")
    else:
        md_lines.append("- No matching public news report found at archive time (zero fabricated articles).")

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("incident_report.json", json.dumps(incident_payload, indent=2) + "\n")
        zf.writestr("news_articles.json", json.dumps(news_data, indent=2) + "\n")
        zf.writestr("what_happened.md", "\n".join(md_lines) + "\n")

    prune_expired_archives(archive_dir, eff_days)
    cloud_sync = sync_zip_to_s3_compatible(zip_path)

    return {
        "archive_zip": zip_name,
        "archive_url": f"/api/archives/{zip_name}",
        "retain_until": retain_until,
        "retention_days": eff_days,
        "what_happened": what_happened,
        "news": news_data,
        "cloud_sync": cloud_sync,
    }


def list_threat_archives(
    archive_dir: Path = DEFAULT_ARCHIVE_DIR,
    retention_days: int = DEFAULT_RETENTION_DAYS,
) -> list[dict[str, Any]]:
    """List saved threat evidence ZIP bundles (newest first)."""
    eff_days = max(90, int(retention_days))
    if not archive_dir.is_dir():
        return []
    files = sorted(archive_dir.glob("threat_*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    out: list[dict[str, Any]] = []
    for p in files:
        st = p.stat()
        created = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)
        out.append(
            {
                "filename": p.name,
                "size_bytes": int(st.st_size),
                "created_at": _utc_iso(created),
                "retain_until": _utc_iso(created + timedelta(days=eff_days)),
                "retention_days": eff_days,
                "download_url": f"/api/archives/{p.name}",
            }
        )
    return out
