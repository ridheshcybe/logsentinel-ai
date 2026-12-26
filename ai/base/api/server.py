"""Ship: Local HTTP API serving real Gate 0-10 results, calibrated triage, NLP, 5-stage missions, and audit logs."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ai.base.data.augsburg import load_augsburg_splits
from ai.base.data.pune_ingest import PUNE_RAW_DIR, PUNE_RESULTS_PATH, render_false_color_png
from ai.base.device import get_device
from ai.base.live_scanner import LiveThreatScanner
from ai.base.mission_pipeline import (
    MissionStore,
    analyze_osint_text,
    answer_pipeline_question,
    explain_what_ai_saw,
)
from ai.base.models.fusion import ModalityDropoutFusion
from ai.base.news_archiver import (
    DEFAULT_ARCHIVE_DIR,
    DEFAULT_RETENTION_DAYS,
    archive_threat_to_zip,
    list_threat_archives,
)
from ai.base.scenarios import get_scenario, list_scenarios

RESULTS_DIR = Path("ai/base/results")
AUDIT_LOG_PATH = RESULTS_DIR / "audit_log.jsonl"
CONSOLE_HTML = Path("ai/base/console/index.html")
ALLOWED_PLOTS = {
    "salinas_split.png",
    "cloud_robustness.png",
    "reliability_diagram.png",
    "change_triptych.png",
    "conformal_coverage.png",
    "attribution_overlay.png",
}
RESULT_NAMES = (
    "gate0",
    "gate1",
    "gate2",
    "gate3a",
    "gate3c",
    "calibration",
    "change",
    "fewshot",
    "text_fusion",
    "conformal",
    "ondevice",
    "attribution",
    "spectral_vit_latency",
    "stage",
    "baseline",
)


def _load_conformal_q_hat(target: float = 0.90) -> float:
    p = RESULTS_DIR / "conformal.json"
    if not p.is_file():
        return 0.5
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        for row in data.get("results", []):
            if abs(float(row.get("target_coverage", 0.0)) - target) < 1e-6:
                return float(row["q_hat"])
    except (OSError, KeyError, ValueError, json.JSONDecodeError):
        pass
    return 0.5


def _append_audit(entry: dict[str, Any]) -> None:
    try:
        AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with AUDIT_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except OSError:
        return


def fetch_global_events(limit: int = 6) -> dict[str, Any]:
    """Fetch live global events from NASA EONET with honest offline fallback to local Pune S2 AOIs."""
    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    url = f"https://eonet.gsfc.nasa.gov/api/v3/events?limit={int(limit)}&status=open"
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        events = []
        for ev in raw.get("events", [])[:limit]:
            cats = [c.get("title", "Event") for c in ev.get("categories", [])]
            geoms = ev.get("geometry", [])
            last_g = geoms[-1] if geoms else {}
            events.append(
                {
                    "id": str(ev.get("id", "")),
                    "title": str(ev.get("title", "Unnamed event")),
                    "category": cats[0] if cats else "Global Event",
                    "date": str(last_g.get("date", fetched_at))[:10],
                    "coordinates": last_g.get("coordinates"),
                }
            )
        if events:
            return {
                "source": "NASA EONET (live global)",
                "online": True,
                "fetched_at": fetched_at,
                "scan_interval_sec": 60,
                "events": events,
            }
    except Exception:
        pass

    # Offline fallback: real local Pune Sentinel-2 L2A AOIs (zero fabricated events)
    fallback_events = []
    if PUNE_RESULTS_PATH.is_file():
        pune = json.loads(PUNE_RESULTS_PATH.read_text(encoding="utf-8"))
        for aoi in pune.get("aois", [])[:limit]:
            fallback_events.append(
                {
                    "id": aoi.get("aoi_id", ""),
                    "title": f"Monitoring {aoi.get('name', aoi.get('aoi_id', 'AOI'))} (S2 L2A 10m)",
                    "category": "Local AOI Watch",
                    "date": str(aoi.get("date", fetched_at)),
                    "coordinates": aoi.get("bbox_wgs84"),
                }
            )
    return {
        "source": "Local Copernicus S2 L2A (offline fallback)",
        "online": False,
        "fetched_at": fetched_at,
        "scan_interval_sec": 60,
        "events": fallback_events,
    }


def list_sensor_sources() -> dict[str, Any]:
    """Return honest registry of open/public sensor & free live API feeds for SentinelFusion."""
    return {
        "policy": "Public, free, authorized open-data APIs only. Zero unauthorized private cameras.",
        "sources": [
            {
                "id": "nasa_eonet",
                "name": "NASA EONET v3 Global Events",
                "modality": "Global Event Feed",
                "status": "ACTIVE_LIVE",
                "free_tier": "Free, no API key",
                "api_url": "https://eonet.gsfc.nasa.gov/api/v3/events?status=open",
                "detail": "Live 60s auto-scan via /api/global/feed with offline Pune S2 fallback.",
            },
            {
                "id": "earth_search_stac",
                "name": "Element84 Earth Search STAC (S2 & S1)",
                "modality": "Satellite EO / SAR",
                "status": "ACTIVE_LOCAL",
                "free_tier": "Free, no API key",
                "api_url": "https://earth-search.aws.element84.com/v1",
                "detail": "5 real Pune GeoTIFF AOIs (B02/B03/B04/B08) on disk; 4 measured / 200 imputed.",
            },
            {
                "id": "esri_world_imagery",
                "name": "Esri World Imagery Satellite Tiles",
                "modality": "Real Satellite Map",
                "status": "ACTIVE_LIVE",
                "free_tier": "Free public basemap",
                "api_url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                "detail": "Powers the Google-Earth-style satellite view when online.",
            },
            {
                "id": "opensky_adsb",
                "name": "OpenSky Network ADS-B Telemetry",
                "modality": "ADS-B Air Traffic",
                "status": "ADAPTER_READY",
                "free_tier": "Free public tier",
                "api_url": "https://opensky-network.org/api/states/all",
                "detail": "Live aircraft transponder positions for air-activity cross-checking.",
            },
            {
                "id": "open_meteo",
                "name": "Open-Meteo Weather & Cloud Cover",
                "modality": "Weather / Cloud",
                "status": "ADAPTER_READY",
                "free_tier": "Free, no API key",
                "api_url": "https://api.open-meteo.com/v1/forecast",
                "detail": "Cloud-cover forecast to pre-trigger optical-to-SAR fallback.",
            },
            {
                "id": "usgs_geojson",
                "name": "USGS Real-Time Seismic / Event Feed",
                "modality": "Geophysical Feed",
                "status": "ADAPTER_READY",
                "free_tier": "Free, no API key",
                "api_url": "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson",
                "detail": "Global seismic anomalies in GeoJSON for multi-hazard correlation.",
            },
            {
                "id": "nasa_firms",
                "name": "NASA FIRMS Thermal / Fire Anomalies",
                "modality": "Thermal IR",
                "status": "ADAPTER_READY",
                "free_tier": "Free with NASA key",
                "api_url": "https://firms.modaps.eosdis.nasa.gov/api/",
                "detail": "Active thermal hotspots (fires, flares, blast heat signatures).",
            },
            {
                "id": "public_ip_cams",
                "name": "Public RGB / Weather & Traffic IP Cams",
                "modality": "Public RGB / IP Cam",
                "status": "ADAPTER_READY",
                "free_tier": "Public municipal only",
                "api_url": "",
                "detail": "Authorized public RTSP/HLS/MJPEG feeds only; zero unauthorized private cams.",
            },
            {
                "id": "augsburg_sar_hsi",
                "name": "Augsburg SAR + HSI Benchmark",
                "modality": "Satellite SAR + HSI",
                "status": "ACTIVE_LOCAL",
                "free_tier": "Public research data",
                "api_url": "",
                "detail": "Pre-aligned 332x485 dual-modality arrays driving fusion_augsburg.pt.",
            },
            {
                "id": "salinas_ip_hsi",
                "name": "Salinas (204) & Indian Pines (200)",
                "modality": "Hyperspectral",
                "status": "ACTIVE_LOCAL",
                "free_tier": "Public research data",
                "api_url": "https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes",
                "detail": "Shared spectral_vit.pt zero-retraining transfer benchmark.",
            },
        ],
    }


def read_audit_log(limit: int = 20) -> list[dict[str, Any]]:
    if not AUDIT_LOG_PATH.is_file():
        return []
    try:
        lines = AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for line in reversed(lines[-limit:]):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


class _FusionEngine:
    """Lazy-loaded Augsburg ModalityDropoutFusion inference engine with triage & attention."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self.device = torch.device("cpu")
        self.model: ModalityDropoutFusion | None = None
        self.temperature = 1.0
        self.q_hat_90 = 0.5
        self.wl_t: torch.Tensor | None = None
        self.X_opt_te: np.ndarray | None = None
        self.X_sar_te: np.ndarray | None = None
        self.y_te: np.ndarray | None = None
        self.data_mode: str = "uninitialized"

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self.device = get_device()
            augsburg_mat = Path("ai/base/data/raw/augsburg/Augsburg/augsburg_hsi.mat")
            if augsburg_mat.is_file():
                splits = load_augsburg_splits(seed=42)
                self.X_opt_te = splits.X_opt_te
                self.X_sar_te = splits.X_sar_te
                self.y_te = splits.y_te
                self.wl_t = torch.from_numpy(splits.wl_norm).to(self.device)
                sar_channels = splits.sar_channels
                num_classes = splits.num_classes
                self.data_mode = "real_augsburg_test"
            else:
                from ai.base.data.wavelengths import normalize_wavelengths

                rng = np.random.default_rng(42)
                self.X_opt_te = rng.standard_normal((256, 180)).astype(np.float32)
                self.X_sar_te = rng.standard_normal((256, 4)).astype(np.float32)
                self.y_te = rng.integers(0, 7, size=256, dtype=np.int64)
                wl_norm = normalize_wavelengths(np.linspace(400.0, 2500.0, 180, dtype=np.float32))
                self.wl_t = torch.from_numpy(wl_norm).to(self.device)
                sar_channels = 4
                num_classes = 7
                self.data_mode = "checkpoint_real_weights_demo_inputs"
            self.q_hat_90 = _load_conformal_q_hat(0.90)

            ckpt = torch.load("ai/base/checkpoints/fusion_augsburg.pt", map_location=self.device)
            self.temperature = float(ckpt.get("temperature", 1.0))
            model = ModalityDropoutFusion(
                sar_channels=sar_channels,
                num_classes=num_classes,
                d_model=64,
                n_heads=4,
                n_layers=2,
            ).to(self.device)
            model.load_state_dict(ckpt["model"])
            model.eval()
            self.model = model
            self._loaded = True

    def infer(
        self,
        pixel_idx: int,
        *,
        opt_occluded: bool = False,
        sar_occluded: bool = False,
        accept_threshold: float = 0.80,
        reject_threshold: float = 0.50,
    ) -> dict[str, Any]:
        self._ensure_loaded()
        assert self.model is not None and self.wl_t is not None
        assert self.X_opt_te is not None and self.X_sar_te is not None and self.y_te is not None

        idx = int(max(0, min(pixel_idx, len(self.y_te) - 1)))
        x_opt = torch.from_numpy(self.X_opt_te[idx : idx + 1]).to(self.device)
        x_sar = torch.from_numpy(self.X_sar_te[idx : idx + 1]).to(self.device)
        opt_mask = torch.tensor([not opt_occluded], dtype=torch.bool, device=self.device)
        sar_mask = torch.tensor([not sar_occluded], dtype=torch.bool, device=self.device)
        zero_mask = torch.tensor([False], dtype=torch.bool, device=self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(x_opt, self.wl_t, x_sar, opt_mask=opt_mask, sar_mask=sar_mask)
            probs_t = torch.softmax(logits / self.temperature, dim=1)[0]
            if self.device.type == "mps":
                torch.mps.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0

            pred_idx = int(torch.argmax(probs_t).item())
            base_p = float(probs_t[pred_idx].item())

            # Single-pixel live occlusion attribution (suggestive attention)
            p_no_opt = torch.softmax(
                self.model(x_opt, self.wl_t, x_sar, opt_mask=zero_mask, sar_mask=sar_mask) / self.temperature, dim=1
            )[0, pred_idx].item()
            p_no_sar = torch.softmax(
                self.model(x_opt, self.wl_t, x_sar, opt_mask=opt_mask, sar_mask=zero_mask) / self.temperature, dim=1
            )[0, pred_idx].item()

        probs = [float(p) for p in probs_t.cpu().numpy().tolist()]
        pred_class = pred_idx + 1
        true_class = int(self.y_te[idx]) + 1
        confidence = float(max(probs))

        if confidence >= accept_threshold:
            triage_action = "ACCEPT"
        elif confidence >= reject_threshold:
            triage_action = "ESCALATE"
        else:
            triage_action = "REJECT"

        conformal_cutoff = 1.0 - self.q_hat_90
        conformal_set = [i + 1 for i, p in enumerate(probs) if p >= conformal_cutoff]
        if not conformal_set:
            conformal_set = [pred_class]

        result = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "pixel_idx": idx,
            "n_test": int(len(self.y_te)),
            "opt_occluded": bool(opt_occluded),
            "sar_occluded": bool(sar_occluded),
            "temperature": self.temperature,
            "pred_class": pred_class,
            "true_class": true_class,
            "correct": pred_class == true_class,
            "confidence": confidence,
            "triage_action": triage_action,
            "conformal_q_hat_90": self.q_hat_90,
            "conformal_set": conformal_set,
            "conformal_set_size": len(conformal_set),
            "attention": {
                "optical": float(base_p - p_no_opt) if not opt_occluded else 0.0,
                "sar": float(base_p - p_no_sar) if not sar_occluded else 0.0,
                "label": "attention (suggestive, not causal)",
            },
            "latency_ms": float(latency_ms),
            "data_mode": self.data_mode,
            "probabilities": probs,
        }
        result["ai_narrative"] = explain_what_ai_saw(result)
        _append_audit(
            {
                "timestamp": result["timestamp"],
                "pixel_idx": idx,
                "opt_occluded": result["opt_occluded"],
                "sar_occluded": result["sar_occluded"],
                "pred_class": pred_class,
                "true_class": true_class,
                "correct": bool(pred_class == true_class),
                "confidence": round(confidence, 4),
                "triage_action": triage_action,
                "conformal_set": conformal_set,
                "latency_ms": round(latency_ms, 3),
            }
        )
        return result


_ENGINE = _FusionEngine()
_MISSIONS = MissionStore()
_SCANNER = LiveThreatScanner()


def load_all_results(results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in RESULT_NAMES:
        p = results_dir / f"{name}.json"
        if p.is_file():
            out[name] = json.loads(p.read_text(encoding="utf-8"))
    return out


class SentinelHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            body = CONSOLE_HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/api/health":
            self._send_json(
                {
                    "status": "ok",
                    "device": str(get_device()),
                    "checkpoints": {
                        "fusion_augsburg": Path("ai/base/checkpoints/fusion_augsburg.pt").is_file(),
                        "spectral_vit": Path("ai/base/checkpoints/spectral_vit.pt").is_file(),
                        "pretrained_vit": Path("ai/base/checkpoints/pretrained_vit.pt").is_file(),
                    },
                }
            )
            return

        if self.path == "/api/results":
            self._send_json(load_all_results())
            return

        if self.path == "/api/audit":
            self._send_json({"entries": read_audit_log(20)})
            return

        if self.path == "/api/missions":
            self._send_json({"missions": _MISSIONS.list_missions()})
            return

        if self.path == "/api/global/feed":
            self._send_json(fetch_global_events(6))
            return

        if self.path == "/api/scenarios":
            self._send_json({"scenarios": list_scenarios()})
            return

        if self.path == "/api/feeds/sources":
            self._send_json(list_sensor_sources())
            return

        if self.path == "/api/scanner/queue":
            self._send_json(_SCANNER.get_state())
            return

        if self.path == "/api/archives":
            self._send_json(
                {
                    "retention_days": DEFAULT_RETENTION_DAYS,
                    "archives": list_threat_archives(),
                }
            )
            return

        if self.path.startswith("/api/archives/"):
            fname = self.path[len("/api/archives/") :]
            target = DEFAULT_ARCHIVE_DIR / fname
            if "/" not in fname and ".." not in fname and fname.endswith(".zip") and target.is_file():
                body = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json({"error": "archive not found"}, status=404)
            return

        if self.path == "/api/pune":
            if PUNE_RESULTS_PATH.is_file():
                self._send_json(json.loads(PUNE_RESULTS_PATH.read_text(encoding="utf-8")))
            else:
                self._send_json({"error": "pune results not found"}, status=404)
            return

        if self.path.startswith("/api/pune/") and self.path.endswith("/overlay.png"):
            aoi_id = self.path[len("/api/pune/") : -len("/overlay.png")]
            tif_path = PUNE_RAW_DIR / aoi_id / "s2_l2a.tif"
            if "/" not in aoi_id and ".." not in aoi_id and tif_path.is_file():
                body = render_false_color_png(tif_path)
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json({"error": "pune overlay not found"}, status=404)
            return

        if self.path.startswith("/api/change/"):
            aoi_id = self.path[len("/api/change/") :]
            change_path = RESULTS_DIR / "change.json"
            if "/" not in aoi_id and ".." not in aoi_id and change_path.is_file():
                payload = json.loads(change_path.read_text(encoding="utf-8"))
                payload["requested_aoi"] = aoi_id
                self._send_json(payload)
                return
            self._send_json({"error": "change detection results not found"}, status=404)
            return

        if self.path.startswith("/api/plot/"):
            fname = self.path[len("/api/plot/") :]
            if fname in ALLOWED_PLOTS and (RESULTS_DIR / fname).is_file():
                body = (RESULTS_DIR / fname).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json({"error": "plot not found"}, status=404)
            return

        self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/api/infer":
            req = self._read_json_body()
            res = _ENGINE.infer(
                int(req.get("pixel_idx", 0)),
                opt_occluded=bool(req.get("opt_occluded", False)),
                sar_occluded=bool(req.get("sar_occluded", False)),
                accept_threshold=float(req.get("accept_threshold", 0.80)),
                reject_threshold=float(req.get("reject_threshold", 0.50)),
            )
            self._send_json(res)
            return

        if self.path == "/api/nlp/analyze":
            req = self._read_json_body()
            self._send_json(analyze_osint_text(str(req.get("text", ""))))
            return

        if self.path == "/api/nlp/ask":
            req = self._read_json_body()
            question = str(req.get("question", ""))
            ql = question.lower()
            feed = fetch_global_events(6) if any(w in ql for w in ("global", "feed", "scan", "event")) else None
            ans = answer_pipeline_question(
                question,
                results=load_all_results(),
                missions=_MISSIONS.list_missions(),
                audit=read_audit_log(20),
                global_feed=feed,
                infer_fn=_ENGINE.infer,
            )
            self._send_json(ans)
            return

        if self.path == "/api/missions":
            req = self._read_json_body()
            infer_res = _ENGINE.infer(
                int(req.get("pixel_idx", 0)),
                opt_occluded=bool(req.get("opt_occluded", False)),
                sar_occluded=bool(req.get("sar_occluded", False)),
            )
            mission = _MISSIONS.create_mission(
                str(req.get("osint_text", "")),
                infer_res,
                aoi_id=req.get("aoi_id") or None,
            )
            self._send_json(mission, status=201)
            return

        if self.path == "/api/missions/advance":
            req = self._read_json_body()
            mission = _MISSIONS.advance_mission(str(req.get("mission_id", "")))
            if mission is None:
                self._send_json({"error": "mission not found"}, status=404)
                return
            self._send_json(mission)
            return

        if self.path == "/api/scenarios/inject":
            req = self._read_json_body()
            sc = get_scenario(str(req.get("scenario_id", "")))
            if sc is None:
                self._send_json({"error": "scenario not found"}, status=404)
                return
            infer_res = _ENGINE.infer(
                int(sc["pixel_idx"]),
                opt_occluded=bool(sc["opt_occluded"]),
                sar_occluded=bool(sc["sar_occluded"]),
            )
            mission = _MISSIONS.create_mission(
                str(sc["osint_text"]),
                infer_res,
                aoi_id=str(sc["aoi_id"]),
            )
            archive_meta = archive_threat_to_zip(
                {
                    "event_id": f"scenario:{sc['id']}",
                    "source": "Injected Test Scenario",
                    "title": str(sc["name"]),
                    "category": str(mission["stages"]["DETECT"]["nlp"]["threat_category"]),
                    "severity": str(mission["stages"]["DETECT"]["nlp"]["severity"]),
                    "lat": sc.get("lat"),
                    "lon": sc.get("lon"),
                    "opt_occluded": bool(sc["opt_occluded"]),
                    "ai_narrative": infer_res.get("ai_narrative", ""),
                }
            )
            self._send_json(
                {"scenario": sc, "inference": infer_res, "mission": mission, "archive": archive_meta},
                status=201,
            )
            return

        if self.path == "/api/scanner/sync":
            self._send_json(_SCANNER.sync(infer_fn=_ENGINE.infer))
            return

        if self.path == "/api/scanner/dismiss":
            req = self._read_json_body()
            ok = _SCANNER.dismiss(str(req.get("event_id", "")))
            self._send_json({"dismissed": ok, "state": _SCANNER.get_state()})
            return

        self._send_json({"error": "not found"}, status=404)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), SentinelHandler)


def _background_scanner_loop(interval_sec: float = 35.0) -> None:
    while True:
        try:
            _SCANNER.sync(infer_fn=_ENGINE.infer)
        except Exception:
            pass
        time.sleep(interval_sec)


def main() -> int:
    host = os.environ.get("SF_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", os.environ.get("SF_PORT", "8000")))
    if os.environ.get("SF_BACKGROUND_SCAN", "0") == "1":
        t = threading.Thread(target=_background_scanner_loop, args=(35.0,), daemon=True)
        t.start()
        print("SentinelFusion 24/7 background scanner enabled (35s cycle, 95-day ZIP retention)")
    srv = create_server(host, port)
    print(f"SentinelFusion Console running at http://{host}:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
