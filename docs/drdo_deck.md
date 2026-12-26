# SentinelFusion — 10-Slide DRDO Deck Outline (CAIR / DYSL-AI)

*Every figure and metric maps to a real file in `ai/base/results/` or `docs/figures/`. Zero hand-typed estimates.*

---

### Slide 1 — Title & TRL Framing
- **Message:** *SentinelFusion: Sensor-Agnostic, Calibrated, Sub-Millisecond Multimodal Triage.*
- **Subtitle:** TRL-3/4 Public-Data Prototype → Proposed 6-Month TRL-5 Pilot for CAIR / DYSL-AI.
- **Visual:** Architecture diagram from `docs/MASTER.md`.

### Slide 2 — The Problem in Tactical ISR
- **Message:** Standard pipelines train one brittle model per sensor, fail silently under cloud, hide spatial leakage, and output uncalibrated logits analysts cannot trust.
- **Key contrast:** One model per dataset vs wavelength-conditioned, honesty-gated fusion.

### Slide 3 — The One Unbelievable-But-True Claim (Two Separate Checkpoints, Both Real)
- **Message:**
  - `spectral_vit.pt`: One checkpoint, zero retraining, classifies **204-band Salinas** (`OA 0.7181`) and **200-band Indian Pines** (`OA 0.4658`) in **`0.502 ms` / `0.501 ms` CPU** (`gate1.json`, `spectral_vit_latency.json`).
  - `fusion_augsburg.pt`: SAR+HSI fusion (`OA 0.8645`) in **`0.655 ms` CPU** (`ondevice.json`, `calibration.json`).

### Slide 4 — Pipeline Trust First (Gate 0)
- **Message:** Before claiming accuracy, prove the split cannot leak.
- **Visual:** `docs/figures/salinas_split.png`.
- **Evidence:** `gate0.json` (`overfit 1.0000`, `shuffle macro-F1 0.0244`, `0` shared 9×9 patch pixels, `16/16` classes covered; PCA+SVM `0.7202`, Tiny CNN `0.7340`).

### Slide 5 — Self-Supervised Pretraining (Gate 2)
- **Message:** Unlabeled multi-sensor scenes yield transferable representations.
- **Evidence:** `gate2.json` — masked spectral reconstruction linear probe (`0.6709`) beats random init (`0.5439`) by **`+0.1270` OA** (MSE `0.0304`).

### Slide 6 — Cloud-Out Robustness & SAR Attribution (Gates 3c, 10)
- **Message:** When optical degrades under cloud, SAR carries the decision — and occlusion attention is stable across seeds (`r = 0.9980`).
- **Visuals:** `docs/figures/cloud_robustness.png` + `ai/base/results/attribution_overlay.png`.
- **Evidence:** `gate3c.json` (`0%→100%` cloud: `0.8645 → 0.7989`), `attribution.json` (SAR-ablation check shifts optical attention `0.1096 → 0.3339`). *Labelled "attention," never "evidence."*

### Slide 7 — Real Indian Geography (Pune Sentinel-2) + Change Sanity (Gate 5)
- **Message:** Five real Copernicus Sentinel-2 L2A AOIs around Pune (`4 measured / 200 imputed` bands, cloud `< 0.01%`).
- **Visual:** `/api/pune/pune_khadakwasla/overlay.png` + `ai/base/results/change_triptych.png`.
- **Mandatory label:** Change `1.0/1.0` is strictly a **synthetic injection sanity check**, paired with un-injected real Pune pair candidate count (`pune.json`, `change.json`).

### Slide 8 — Limitations & The Cross-Cutting Calibration Finding (Gates 3a, 4, 6, 7, 8, 9)
- **Headline finding:** *Temperature scaling and conformal prediction both assume exchangeability; the remote-sensing val→test shift violates it, degrading calibration by 5–6 points. We quantify this rather than tune it away, and treat cross-domain calibration as the central open problem.*
- **Visuals:** `docs/figures/reliability_diagram.png` + `ai/base/results/conformal_coverage.png`.
- **Other honest limits:** Raw SAR FFT co-reg failed (`gate3a.json`), few-shot variance (`fewshot.json`), synthetic public captions (`text_fusion.json`), INT8 no CPU speedup & no mobile device tested (`ondevice.json`).

### Slide 9 — Five-Phase DRDO Roadmap
- **Message:** Disciplined progression from TRL-3/4 prototype to TRL-6 embedded qualification (Phase 1 W1–4 → Phase 2 M1–3 → Phase 3 M3–6 → Phase 4 M6–9 → Phase 5 M9–12).

### Slide 10 — The 6-Month Ask (CARS / DIA-CoE / TDF Pilot)
- **Ask:** (1) Indian multi-sensor EO/SAR imagery with real change events; (2) one ruggedized edge target (Jetson Orin / tactical x86); (3) one CAIR / DYSL-AI analyst for a blind trust study.
- **Close:** Reproducible repo, 16 passing tests, zero fabricated metrics.

---

## 4-Minute Live Demo Script (Cold, Offline)

1. **0:00–0:50 — Real Indian Map:** Open console (`GET /`), select Pune Khadakwasla overlay (`GET /api/pune/pune_khadakwasla/overlay.png`), point out explicit `4 measured / 200 imputed` band badge.
2. **0:50–1:50 — One Model, Two Sensors:** Run `spectral_vit.pt` results from `GET /api/results` (`gate1`) + `spectral_vit_latency.json` showing both 204-band (`0.502 ms`) and 200-band (`0.501 ms`) inference from one file.
3. **1:50–2:55 — Cloud-Out Optical:** Toggle `opt_occluded` on live `POST /api/infer` (`fusion_augsburg.pt`, `0.655 ms` CPU) and show `cloud_robustness.png`.
4. **2:55–4:00 — Honest Calibration & Ask:** Show `reliability_diagram.png` + `conformal_coverage.png`, state the exchangeability finding plainly, and close on the 6-month pilot ask.
