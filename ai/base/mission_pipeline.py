"""Offline NLP threat analyzer and 5-stage end-to-end mission lifecycle store."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STAGES = ("DETECT", "PLAN", "OPERATE", "EXTRACT", "REPORT")
MISSIONS_PATH = Path("ai/base/results/missions.json")

_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "armor/convoy": ("convoy", "tank", "armor", "armour", "truck", "vehicle", "column", "mechanized", "artillery"),
    "air_activity": ("aircraft", "jet", "uav", "drone", "helicopter", "airbase", "runway", "airfield", "sortie"),
    "infrastructure_change": ("bridge", "depot", "bunker", "dam", "warehouse", "construction", "crater", "road", "trench"),
    "weather_occlusion": ("cloud", "fog", "smoke", "rain", "haze", "storm", "overcast", "obscured", "monsoon"),
    "general_recon": ("movement", "patrol", "camp", "activity", "perimeter", "site", "sector", "signal"),
}

_AOI_KEYWORDS: dict[str, str] = {
    "khadakwasla": "pune_khadakwasla",
    "dam": "pune_khadakwasla",
    "hinjewadi": "pune_hinjewadi",
    "lohegaon": "pune_lohegaon",
    "airbase": "pune_lohegaon",
    "mulshi": "pune_mulshi",
    "chakan": "pune_chakan",
    "industrial": "pune_chakan",
}

_HIGH_TERMS = ("attack", "breach", "hostile", "convoy", "missile", "artillery", "runway", "dam", "critical", "urgent")
_MED_TERMS = ("movement", "construction", "drone", "uav", "smoke", "anomaly", "depot", "patrol")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def analyze_osint_text(text: str) -> dict[str, Any]:
    """Deterministic offline NLP analysis (keyword + hashed vector scoring)."""
    cleaned = (text or "").strip()
    lower = cleaned.lower()
    tokens = [t.strip(".,;:!?()[]{}\"'") for t in lower.split() if t.strip(".,;:!?()[]{}\"'")]

    best_cat = "general_recon"
    best_hits: list[str] = []
    all_scores: dict[str, int] = {}
    for cat, kws in _CATEGORY_KEYWORDS.items():
        hits = [kw for kw in kws if kw in lower]
        all_scores[cat] = len(hits)
        if len(hits) > len(best_hits):
            best_cat = cat
            best_hits = hits

    high_hits = [t for t in _HIGH_TERMS if t in lower]
    med_hits = [t for t in _MED_TERMS if t in lower]
    if high_hits:
        severity = "HIGH"
    elif med_hits or (best_cat != "weather_occlusion" and len(best_hits) >= 2):
        severity = "MEDIUM"
    else:
        severity = "LOW"

    aoi_hint = "pune_khadakwasla"
    for key, aoi in _AOI_KEYWORDS.items():
        if key in lower:
            aoi_hint = aoi
            break

    # Deterministic 8-d embedding digest for traceability
    digest = hashlib.blake2b(lower.encode("utf-8"), digest_size=8).hexdigest()
    nlp_conf = min(0.95, 0.45 + 0.12 * len(best_hits) + 0.08 * len(high_hits) + 0.04 * len(med_hits))
    if not tokens:
        nlp_conf = 0.0

    return {
        "text": cleaned,
        "token_count": len(tokens),
        "threat_category": best_cat,
        "severity": severity,
        "matched_terms": sorted(set(best_hits + high_hits + med_hits)),
        "category_scores": all_scores,
        "aoi_hint": aoi_hint,
        "nlp_confidence": float(round(nlp_conf, 4)),
        "embedding_id": digest,
        "caveat": "Offline prototype NLP on public/synthetic text, not classified OSINT.",
    }


def explain_what_ai_saw(infer_result: dict[str, Any], nlp_result: dict[str, Any] | None = None) -> str:
    """Translate raw model outputs + optional NLP analysis into a plain-English analyst brief."""
    pred = infer_result.get("pred_class", "?")
    conf = float(infer_result.get("confidence", 0.0)) * 100.0
    triage = str(infer_result.get("triage_action", "ESCALATE"))
    lat = float(infer_result.get("latency_ms", 0.0))
    cset = infer_result.get("conformal_set", [])
    att = infer_result.get("attention", {}) or {}
    opt_a = float(att.get("optical", 0.0))
    sar_a = float(att.get("sar", 0.0))
    opt_off = bool(infer_result.get("opt_occluded", False))
    sar_off = bool(infer_result.get("sar_occluded", False))

    if opt_off and not sar_off:
        mod_note = "Optical was occluded by cloud, so the model relied on SAR radar (graceful fallback)."
    elif sar_off and not opt_off:
        mod_note = "SAR was unavailable, so the model relied on optical spectral bands only."
    elif opt_off and sar_off:
        mod_note = "Both optical and SAR feeds were occluded; prediction is degraded and requires re-tasking."
    elif sar_a >= opt_a:
        mod_note = f"SAR attention ({sar_a:.3f}) contributed more than optical ({opt_a:.3f}) — suggestive attention, not causal evidence."
    else:
        mod_note = f"Optical attention ({opt_a:.3f}) contributed more than SAR ({sar_a:.3f}) — suggestive attention, not causal evidence."

    unc_note = (
        f"Conformal 90% set contains {len(cset)} class(es): {cset}."
        if cset
        else "Conformal set unavailable."
    )
    parts = [
        f"The model classified this pixel as Class {pred} with {conf:.1f}% calibrated confidence ({triage}) in {lat:.2f} ms.",
        mod_note,
        unc_note,
    ]
    if nlp_result:
        terms = ", ".join(nlp_result.get("matched_terms", [])) or "none"
        parts.append(
            f"NLP context tagged this as {nlp_result.get('threat_category', 'general_recon')} "
            f"({nlp_result.get('severity', 'LOW')} severity; matched terms: {terms})."
        )
    return " ".join(parts)


def answer_pipeline_question(
    question: str,
    *,
    results: dict[str, Any],
    missions: list[dict[str, Any]],
    audit: list[dict[str, Any]],
    global_feed: dict[str, Any] | None = None,
    infer_fn: Any | None = None,
) -> dict[str, Any]:
    """Answer natural-language questions grounded strictly in live pipeline JSONs and real inference."""
    q = (question or "").strip()
    ql = q.lower()
    answers: list[str] = []
    domains: list[str] = []
    sources: list[str] = []
    live_inf: dict[str, Any] | None = None

    # 1. Live pixel inference query (e.g. "pixel 42 under cloud")
    px_match = re.search(r"pixel\s*#?\s*(\d+)", ql)
    if px_match and infer_fn is not None:
        px = int(px_match.group(1))
        opt_off = any(w in ql for w in ("cloud", "occlud", "no optical", "without optical"))
        sar_off = any(w in ql for w in ("no sar", "without sar", "sar drop", "sar off"))
        live_inf = infer_fn(px, opt_occluded=opt_off, sar_occluded=sar_off)
        answers.append(explain_what_ai_saw(live_inf))
        domains.append("live_inference")
        sources.append("fusion_augsburg.pt (live)")

    # 2. Accuracy / Gates / Sensors
    if any(w in ql for w in ("accuracy", "score", "oa", "f1", "gate", "salinas", "indian pines", "sensor", "transfer", "ssl", "pretrain")):
        g0 = results.get("gate0", {})
        g1 = results.get("gate1", {})
        g2 = results.get("gate2", {})
        g3c = results.get("gate3c", {})
        if g1:
            answers.append(
                f"Gate 1 shared SpectralViT (one checkpoint, zero retraining): Salinas 204-band OA {g1['salinas']['test_oa']:.4f} "
                f"(F1 {g1['salinas']['test_macro_f1']:.4f}), Indian Pines 200-band OA {g1['indian_pines']['test_oa']:.4f} "
                f"(F1 {g1['indian_pines']['test_macro_f1']:.4f})."
            )
            sources.append("gate1.json")
        if g0:
            answers.append(f"Gate 0 Salinas sanity passed={g0.get('all_passed')} (PCA+SVM OA {g0.get('baseline_oa', 0):.4f}, CNN OA {g0.get('cnn_oa', 0):.4f}).")
            sources.append("gate0.json")
        if g2:
            answers.append(f"Gate 2 SSL linear probe gained +{g2.get('oa_gain', 0):.4f} OA over random init.")
            sources.append("gate2.json")
        if g3c and g3c.get("cloud_robustness_curve"):
            answers.append(f"Gate 3c Augsburg fusion OA is {g3c['cloud_robustness_curve'][0]['oa']:.4f} at 0% cloud.")
            sources.append("gate3c.json")
        domains.append("gates_accuracy")

    # 3. Latency / On-Device / INT8
    if any(w in ql for w in ("latency", "speed", "fast", "ms", "cpu", "int8", "quant", "on-device", "edge", "phone", "mobile")):
        lv = results.get("spectral_vit_latency", {})
        od = results.get("ondevice", {})
        if lv:
            answers.append(
                f"spectral_vit.pt CPU float32 latency: {lv['salinas_204_bands']['median_ms']:.3f} ms (204 bands) and "
                f"{lv['indian_pines_200_bands']['median_ms']:.3f} ms (200 bands)."
            )
            sources.append("spectral_vit_latency.json")
        if od:
            answers.append(
                f"fusion_augsburg.pt CPU FP32 is {od['latency_cpu_fp32']['median_ms']:.3f} ms (OA {od['float32_test_oa']:.4f}); "
                f"dynamic INT8 is {od['latency_cpu_int8']['median_ms']:.3f} ms (OA {od['int8_test_oa']:.4f}, delta {od['oa_delta']:+.4f}). "
                "No CPU speedup at this size and no mobile device tested."
            )
            sources.append("ondevice.json")
        domains.append("latency_ondevice")

    # 4. Calibration / Conformal / Uncertainty
    if any(w in ql for w in ("calibrat", "ece", "conformal", "uncertaint", "temperature", "exchangeab", "shift", "degrad", "trust")):
        cal = results.get("calibration", {})
        cf = results.get("conformal", {})
        if cal:
            answers.append(
                f"Temperature scaling T={cal.get('temperature', 0):.4f}: ECE before {cal.get('ece_before', 0):.4f} "
                f"-> after {cal.get('ece_after', 0):.4f}."
            )
            sources.append("calibration.json")
        if cf:
            answers.append(cf.get("finding", "Conformal coverage shows val->test shift."))
            sources.append("conformal.json")
        domains.append("calibration_conformal")

    # 5. Cloud / SAR / Attention / Explainability
    if any(w in ql for w in ("cloud", "sar", "radar", "attention", "explain", "why", "attrib", "occlud", "optical")):
        if "live_inference" not in domains:
            g3c = results.get("gate3c", {})
            at = results.get("attribution", {})
            if g3c and g3c.get("cloud_robustness_curve"):
                c0 = g3c["cloud_robustness_curve"][0]["oa"]
                c100 = g3c["cloud_robustness_curve"][-1]["oa"]
                answers.append(f"Under 0% -> 100% optical cloud occlusion, Augsburg fusion OA moves gracefully from {c0:.4f} to {c100:.4f} (SAR always on).")
                sources.append("gate3c.json")
            if at:
                answers.append(
                    f"Per-modality attention (suggestive, not causal): optical {at['mean_optical_attribution']:.4f}, "
                    f"SAR {at['mean_sar_attribution']:.4f}, cross-seed stability r={at['cross_seed_stability_corr']:.4f}."
                )
                sources.append("attribution.json")
            domains.append("cloud_sar_attention")

    # 6. Pune / Change Detection
    if any(w in ql for w in ("pune", "sentinel", "change", "india", "aoi", "khadakwasla", "lohegaon")):
        chg = results.get("change", {})
        if chg:
            answers.append(
                f"Change detection ({chg.get('aoi_id')}) achieved R={chg.get('recall', 0):.4f}/P={chg.get('precision', 0):.4f} "
                "on synthetic injection sanity only (never a capability metric). Real un-injected Pune pair reports candidate counts only."
            )
            sources.append("change.json")
        domains.append("pune_change")

    # 7. Audit / Correctness
    if any(w in ql for w in ("correct", "wrong", "incorrect", "audit", "how many")):
        total = len(audit)
        right = sum(1 for e in audit if e.get("correct") is True)
        if total > 0:
            answers.append(f"Audit ledger: {right} / {total} recent predictions were CORRECT ({(right / total) * 100:.1f}%).")
        else:
            answers.append("Audit ledger is empty. Run triage on any pixel to record live CORRECT/INCORRECT outcomes.")
        sources.append("audit_log.jsonl")
        domains.append("audit")

    # 8. Threats / Missions / Global Feed
    if any(w in ql for w in ("threat", "mission", "extract", "report", "global", "feed", "scan", "active", "status")):
        if missions:
            latest = missions[0]
            answers.append(
                f"{len(missions)} mission(s) logged. Latest: {latest['mission_id']} at {latest['aoi_id']} "
                f"(stage {latest['current_stage']}, severity {latest['stages']['DETECT']['nlp']['severity']})."
            )
            sources.append("missions.json")
        else:
            answers.append("No active threat missions right now. Soldier status is CLEAR.")
        if global_feed and global_feed.get("events"):
            answers.append(f"Global feed ({global_feed.get('source')}): {len(global_feed['events'])} open event(s) available for analyst review.")
            sources.append("global_feed")
        domains.append("missions_global")

    if not answers:
        g1 = results.get("gate1", {})
        od = results.get("ondevice", {})
        answers.append(
            "SentinelFusion is live and offline-ready. Ask me about: accuracy/gates (G0-G10), latency/INT8, "
            "calibration/conformal shift, cloud/SAR robustness, Pune change sanity, audit CORRECT/INCORRECT counts, "
            "active missions/global feed, or say 'pixel 0 under cloud' for live checkpoint inference. "
            f"(Current snapshot: SpectralViT Salinas OA {g1.get('salinas', {}).get('test_oa', 0):.4f}; "
            f"Fusion CPU {od.get('latency_cpu_fp32', {}).get('median_ms', 0):.3f} ms.)"
        )
        domains.append("overview")
        sources.extend(["gate1.json", "ondevice.json"])

    return {
        "question": q,
        "answer": " ".join(answers),
        "matched_domains": domains,
        "sources": sorted(set(sources)),
        "live_inference": live_inf,
    }


def _build_mission_record(
    mission_id: str,
    osint_text: str,
    infer_result: dict[str, Any],
    aoi_id: str | None = None,
) -> dict[str, Any]:
    nlp = analyze_osint_text(osint_text)
    target_aoi = aoi_id or nlp["aoi_hint"]
    now = _utc_now()

    clouded = bool(infer_result.get("opt_occluded", False))
    sar_dropped = bool(infer_result.get("sar_occluded", False))
    triage = str(infer_result.get("triage_action", "ESCALATE"))
    conf = float(infer_result.get("confidence", 0.0))
    cat = nlp["threat_category"]
    sev = nlp["severity"]

    if clouded and not sar_dropped:
        sensor_tasking = "SAR-primary active (optical occluded by cloud)"
    elif sar_dropped and not clouded:
        sensor_tasking = "Optical-primary active (SAR feed unavailable)"
    elif clouded and sar_dropped:
        sensor_tasking = "DEGRADED — both feeds occluded; request UAV re-task"
    else:
        sensor_tasking = "Dual-modality EO+SAR fusion active"

    coa = (
        f"Verify {cat} signature at {target_aoi} via persistent tasking"
        if triage in ("ESCALATE", "REJECT") or sev == "HIGH"
        else f"Monitor {target_aoi} on routine revisit cadence"
    )
    extraction_status = "GREEN — Corridor clear" if (not sar_dropped and conf >= 0.5) else "AMBER — Hold pending sensor confirmation"

    return {
        "mission_id": mission_id,
        "created_at": now,
        "aoi_id": target_aoi,
        "current_stage": "DETECT",
        "current_stage_index": 0,
        "stages": {
            "DETECT": {
                "timestamp": now,
                "status": "ACTIVE",
                "triage_action": triage,
                "confidence": conf,
                "pred_class": infer_result.get("pred_class"),
                "conformal_set": infer_result.get("conformal_set", []),
                "attention": infer_result.get("attention", {}),
                "latency_ms": infer_result.get("latency_ms", 0.0),
                "ai_narrative": explain_what_ai_saw(infer_result, nlp),
                "nlp": nlp,
            },
            "PLAN": {
                "status": "PENDING",
                "course_of_action": coa,
                "sensor_tasking": sensor_tasking,
                "priority": sev,
                "human_approval_required": triage != "ACCEPT" or sev == "HIGH",
            },
            "OPERATE": {
                "status": "PENDING",
                "active_sensors": sensor_tasking,
                "opt_occluded": clouded,
                "sar_occluded": sar_dropped,
                "edge_latency_ms": infer_result.get("latency_ms", 0.0),
                "telemetry": f"Pixel #{infer_result.get('pixel_idx', 0)} tracked • conformal set size {infer_result.get('conformal_set_size', 0)}",
            },
            "EXTRACT": {
                "status": "PENDING",
                "corridor_status": extraction_status,
                "exfil_window": "T+00:15 to T+00:45 (simulated tactical window)",
                "checklist": [
                    "Confirm SAR/EO target state before egress",
                    "Attach audit log hash to handoff packet",
                    "Verify soldier comms check-in",
                ],
            },
            "REPORT": {
                "status": "PENDING",
                "summary": (
                    f"AAR [{mission_id}] — AOI {target_aoi} | Threat: {cat} ({sev}) | "
                    f"Model triage: {triage} (conf {conf:.3f}, T={infer_result.get('temperature', 1.0):.3f}) | "
                    f"Sensor posture: {sensor_tasking}."
                ),
                "caveats": [
                    "Calibration caveat: val->test shift degrades ECE/conformal coverage by 5-6 pts.",
                    "Attribution is suggestive attention, not causal evidence.",
                    "NLP analysis uses offline public/synthetic keywords, not classified OSINT.",
                ],
            },
        },
        "history": [{"stage": "DETECT", "at": now, "note": "Created from live checkpoint inference + NLP"}],
    }


class MissionStore:
    """Thread-safe JSON-backed store for end-to-end 5-stage missions."""

    def __init__(self, path: Path = MISSIONS_PATH) -> None:
        self.path = path
        self._lock = threading.Lock()

    def _read_all(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _write_all(self, missions: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(missions[-50:], indent=2) + "\n", encoding="utf-8")

    def list_missions(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(reversed(self._read_all()))

    def get_mission(self, mission_id: str) -> dict[str, Any] | None:
        with self._lock:
            for m in self._read_all():
                if m.get("mission_id") == mission_id:
                    return m
            return None

    def create_mission(
        self,
        osint_text: str,
        infer_result: dict[str, Any],
        aoi_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            missions = self._read_all()
            mission_id = f"SF-M-{int(time.time() * 1000) % 1000000:06d}"
            rec = _build_mission_record(mission_id, osint_text, infer_result, aoi_id=aoi_id)
            missions.append(rec)
            self._write_all(missions)
            return rec

    def advance_mission(self, mission_id: str) -> dict[str, Any] | None:
        with self._lock:
            missions = self._read_all()
            for m in missions:
                if m.get("mission_id") == mission_id:
                    idx = int(m.get("current_stage_index", 0))
                    if idx < len(STAGES) - 1:
                        prev_stage = STAGES[idx]
                        m["stages"][prev_stage]["status"] = "COMPLETE"
                        idx += 1
                        new_stage = STAGES[idx]
                        m["current_stage_index"] = idx
                        m["current_stage"] = new_stage
                        now = _utc_now()
                        m["stages"][new_stage]["status"] = "ACTIVE" if idx < len(STAGES) - 1 else "COMPLETE"
                        m["stages"][new_stage]["timestamp"] = now
                        m.setdefault("history", []).append(
                            {"stage": new_stage, "at": now, "note": f"Advanced from {prev_stage}"}
                        )
                        self._write_all(missions)
                    return m
            return None
