"""Goal Stage: Cold offline rehearsal verifying all 4 conference demo beats."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path

from ai.base.api.server import create_server


def _get_json(url: str) -> tuple[int, dict]:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _get_bytes(url: str) -> tuple[int, bytes]:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return resp.status, resp.read()


def _post_json(url: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def main() -> int:
    t0 = time.perf_counter()
    srv = create_server("127.0.0.1", 0)
    host, port = srv.server_address
    base = f"http://{host}:{port}"
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    beats: dict[str, dict] = {}
    try:
        # Beat 1: Live Pune S2 map
        s_pune, pune = _get_json(f"{base}/api/pune")
        aois = pune.get("aois", [])
        first_id = aois[0]["aoi_id"] if aois else ""
        s_ov, ov_bytes = _get_bytes(f"{base}/api/pune/{first_id}/overlay.png") if first_id else (0, b"")
        beats["beat1_pune_s2"] = {
            "passed": bool(s_pune == 200 and len(aois) == 5 and s_ov == 200 and ov_bytes.startswith(b"\x89PNG")),
            "n_aois": len(aois),
            "first_aoi": first_id,
            "overlay_bytes": len(ov_bytes),
        }

        # Beat 2: One model, any sensor (Gate 1 results present)
        s_res, results = _get_json(f"{base}/api/results")
        has_g1 = "gate1" in results
        beats["beat2_one_model_any_sensor"] = {
            "passed": bool(s_res == 200 and has_g1),
            "results_keys": sorted(results.keys()),
        }

        # Beat 3: Cloud-out optical, SAR keeps working
        s_full, inf_full = _post_json(f"{base}/api/infer", {"pixel_idx": 0, "opt_occluded": False, "sar_occluded": False})
        s_cld, inf_cld = _post_json(f"{base}/api/infer", {"pixel_idx": 0, "opt_occluded": True, "sar_occluded": False})
        sum_full = sum(inf_full.get("probabilities", []))
        sum_cld = sum(inf_cld.get("probabilities", []))
        beats["beat3_cloud_robustness"] = {
            "passed": bool(
                s_full == 200 and s_cld == 200 and abs(sum_full - 1.0) < 1e-4 and abs(sum_cld - 1.0) < 1e-4
            ),
            "full_confidence": float(inf_full.get("confidence", 0.0)),
            "clouded_confidence": float(inf_cld.get("confidence", 0.0)),
            "full_prob_sum": float(sum_full),
            "clouded_prob_sum": float(sum_cld),
        }

        # Beat 4: Console HTML + calibrated inference
        s_html, html_bytes = _get_bytes(f"{base}/")
        beats["beat4_console_triage"] = {
            "passed": bool(
                s_html == 200 and len(html_bytes) > 0 and "temperature" in inf_full and "confidence" in inf_full
            ),
            "console_bytes": len(html_bytes),
            "temperature": float(inf_full.get("temperature", 0.0)),
        }
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)

    elapsed = time.perf_counter() - t0
    all_passed = all(b["passed"] for b in beats.values()) and elapsed < 240.0
    payload = {
        "all_beats_passed": bool(all_passed),
        "elapsed_seconds": float(elapsed),
        "under_4_min": bool(elapsed < 240.0),
        "beats": beats,
    }
    out_path = Path("ai/base/results/stage.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"stage all_beats_passed={all_passed} | elapsed={elapsed:.2f}s | saved {out_path}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
