# SentinelFusion — 4-Minute Stage Demo Outline

*All metrics are read live from `ai/base/results/*.json` or the running server. Zero hand-typed numbers.*

## Beat 1 — Real Indian Geography (Pune Sentinel-2 AOIs)
- Show `GET /api/pune` and `GET /api/pune/<aoi_id>/overlay.png` in the console.
- Source: `ai/base/results/pune.json` (5 real Copernicus Sentinel-2 L2A AOIs, 10 m, B02/B03/B04/B08).
- Honesty point: console explicitly flags `4 measured / 200 imputed` spectral positions.

## Beat 2 — One Model, Any Sensor
- Show Gate 1 results from `GET /api/results` -> `gate1` (`ai/base/results/gate1.json`).
- Same shared `SpectralViT` weights (`ai/base/checkpoints/spectral_vit.pt`) classify both 204-band Salinas and 200-band Indian Pines with no per-sensor retraining.
- Mention Goal 2 SSL pretraining evidence in `ai/base/results/gate2.json`.

## Beat 3 — Cloud-Out the Optical, SAR Keeps Working
- Show `cloud_robustness.png` (`GET /api/plot/cloud_robustness.png`) and `ai/base/results/gate3c.json`.
- Run live `POST /api/infer` with `opt_occluded: false` vs `opt_occluded: true` on the same test pixel.
- Point out graceful confidence/OA shift with SAR still active.

## Beat 4 — Calibrated Operator Console Triage
- Show `reliability_diagram.png` (`ai/base/results/reliability_diagram.png`) and `ai/base/results/calibration.json`.
- Run live `POST /api/infer` from the console (`GET /`): probability vector sums to 1.0, temperature-scaled confidence, accept/reject/escalate decision.
- Close with the single claim: *One set of weights ingests optical, hyperspectral, and SAR imagery, triages with calibrated confidence, and runs on a laptop.*

## Offline Verification Command
```bash
PYTHONPATH=. /usr/local/bin/python3.11 ai/base/scripts/rehearse_stage.py
```
Evidence written to `ai/base/results/stage.json`.

## Limitations & Key Labels
- **Cross-cutting calibration finding (G3c, G4, G8):** Temperature scaling and conformal prediction both assume exchangeability; the remote-sensing val→test shift violates it, degrading calibration by 5–6 points. We quantify this rather than tune it away, and treat cross-domain calibration as the central open problem.
- **G5 (Change):** `1.0/1.0` is a **synthetic injection sanity check** — never print without `"synthetic injection"`.
- **G7 (Text):** Uses **synthetic public captions**, not classified OSINT.
- **G9 (On-device):** Claim is **on-device readiness** (no mobile device tested; INT8 matches float32 accuracy without CPU speedup at this model size).
- **G10 (Explainability):** Labelled **attention** (suggestive, not causal evidence).
