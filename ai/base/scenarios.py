"""Injectable operational test-case scenarios for live SentinelFusion demos and QA."""

from __future__ import annotations

from typing import Any

SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "id": "clear_fusion_accept",
        "name": "Clear Dual-Modality EO+SAR",
        "description": "Routine clear-sky pass over Hinjewadi with both optical and SAR feeds healthy.",
        "aoi_id": "pune_hinjewadi",
        "lat": 18.59,
        "lon": 73.73,
        "pixel_idx": 0,
        "opt_occluded": False,
        "sar_occluded": False,
        "osint_text": "Routine perimeter activity check near Hinjewadi sector under clear sky.",
        "expected_behavior": "Dual EO+SAR fusion active; calibrated confidence and attention bars populated.",
    },
    {
        "id": "cloud_occlusion_sar_fallback",
        "name": "Monsoon Cloud → SAR Fallback",
        "description": "Heavy optical cloud cover over Khadakwasla Dam; SAR radar remains online.",
        "aoi_id": "pune_khadakwasla",
        "lat": 18.43,
        "lon": 73.77,
        "pixel_idx": 12,
        "opt_occluded": True,
        "sar_occluded": False,
        "osint_text": "Heavy monsoon cloud cover obscuring Khadakwasla dam; optical feed lost.",
        "expected_behavior": "Optical occluded; model falls back to SAR-primary gracefully.",
    },
    {
        "id": "sar_jamming_optical_only",
        "name": "SAR Dropout / Jamming",
        "description": "Simulated SAR feed loss near Lohegaon Airbase; optical HSI remains online.",
        "aoi_id": "pune_lohegaon",
        "lat": 18.58,
        "lon": 73.92,
        "pixel_idx": 25,
        "opt_occluded": False,
        "sar_occluded": True,
        "osint_text": "Intermittent SAR radar jamming reported near Lohegaon airbase perimeter.",
        "expected_behavior": "SAR dropped; model runs optical-primary and flags sensor posture.",
    },
    {
        "id": "dual_degraded_escalate",
        "name": "Dual-Sensor Outage (Degraded)",
        "description": "Worst-case stress test where both optical and SAR feeds are occluded.",
        "aoi_id": "pune_khadakwasla",
        "lat": 18.44,
        "lon": 73.76,
        "pixel_idx": 7,
        "opt_occluded": True,
        "sar_occluded": True,
        "osint_text": "Critical outage: both optical and SAR feeds obscured by storm over dam.",
        "expected_behavior": "Degraded prediction; operator approval required and UAV re-task recommended.",
    },
    {
        "id": "high_severity_convoy_osint",
        "name": "High-Severity Hostile Convoy",
        "description": "Urgent OSINT report of hostile armored convoy movement near Chakan.",
        "aoi_id": "pune_chakan",
        "lat": 18.76,
        "lon": 73.86,
        "pixel_idx": 42,
        "opt_occluded": False,
        "sar_occluded": False,
        "osint_text": "Urgent: hostile armored convoy movement spotted entering Chakan industrial corridor.",
        "expected_behavior": "NLP flags armor/convoy HIGH severity; creates 5-stage mission requiring approval.",
    },
    {
        "id": "uav_airbase_runway",
        "name": "UAV Activity Under Smoke",
        "description": "Drone sighting near Lohegaon runway with smoke/haze occluding optical view.",
        "aoi_id": "pune_lohegaon",
        "lat": 18.59,
        "lon": 73.91,
        "pixel_idx": 88,
        "opt_occluded": True,
        "sar_occluded": False,
        "osint_text": "Unidentified UAV drone activity near Lohegaon airbase runway under smoke and haze.",
        "expected_behavior": "NLP flags air_activity HIGH; SAR-primary active due to smoke occlusion.",
    },
    {
        "id": "mulshi_infrastructure_change",
        "name": "Bridge / Road Change Anomaly",
        "description": "Reported new construction near Mulshi Valley bridge corridor.",
        "aoi_id": "pune_mulshi",
        "lat": 18.50,
        "lon": 73.52,
        "pixel_idx": 105,
        "opt_occluded": False,
        "sar_occluded": False,
        "osint_text": "New road construction and bridge anomaly reported in Mulshi valley sector.",
        "expected_behavior": "NLP flags infrastructure_change MEDIUM; creates mission for analyst verification.",
    },
    {
        "id": "turret_repositioning",
        "name": "Turret / Armor Repositioning",
        "description": "Simulated turret and armored vehicle movement along Khadakwasla ridge.",
        "aoi_id": "pune_khadakwasla",
        "lat": 18.43,
        "lon": 73.77,
        "pixel_idx": 64,
        "opt_occluded": False,
        "sar_occluded": False,
        "osint_text": "Turret and armored vehicle repositioning detected along Khadakwasla ridge.",
        "expected_behavior": "Plots red pulsing armor/turret anomaly on the globe and opens HIGH/MED triage.",
    },
    {
        "id": "artillery_shelling_impact",
        "name": "Artillery Shelling / Crater",
        "description": "Simulated artillery bomb shelling and fresh impact crater under smoke near Mulshi.",
        "aoi_id": "pune_mulshi",
        "lat": 18.50,
        "lon": 73.52,
        "pixel_idx": 77,
        "opt_occluded": True,
        "sar_occluded": False,
        "osint_text": "Artillery bomb shelling and fresh impact crater detected under smoke near Mulshi valley.",
        "expected_behavior": "Plots red pulsing shelling anomaly on globe; SAR-primary fallback active under smoke.",
    },
)


def list_scenarios() -> list[dict[str, Any]]:
    return [dict(s) for s in SCENARIOS]


def get_scenario(scenario_id: str) -> dict[str, Any] | None:
    for s in SCENARIOS:
        if s["id"] == scenario_id:
            return dict(s)
    return None
