# SentinelFusion — Technical Brief for DRDO (CAIR / DYSL-AI)

**Classification:** Unclassified / Public-Data Prototype  
**Maturity:** TRL-3/4 (Verified Proof-of-Concept) → Proposed TRL-5 Pilot  
**Target Panel:** Centre for Artificial Intelligence and Robotics (CAIR) / DRDO Young Scientist Laboratory — AI (DYSL-AI)  
**Evidence Policy:** Every quantitative claim below traces directly to a generated JSON file in `ai/base/results/`. Zero numbers are typed from memory or tuned on test sets.

---

## 1. Executive Summary & The Core Technical Claim

SentinelFusion is an open, reproducible, multimodal remote-sensing intelligence stack built around **wavelength-conditioned tokenization**, **SAR–optical modality dropout**, **explicit uncertainty quantification**, and **evidence-backed evaluation**.

To avoid overclaiming before a technical review board, we state our two proven checkpoint capabilities cleanly and separately:

1. **Cross-Sensor Spectral Transfer (`spectral_vit.pt`):** One shared ViT checkpoint, trained once with zero per-sensor retraining, classifies both **204-band Salinas** (`OA 0.7181`, `Macro-F1 0.8098`) and **200-band Indian Pines** (`OA 0.4658`, `Macro-F1 0.4381`) in **0.502 ms** (204 bands) and **0.501 ms** (200 bands) median single-sample CPU latency (`float32`).
2. **Cloud-Robust Multimodal Fusion & Calibration (`fusion_augsburg.pt`):** One SAR+HSI fusion checkpoint fuses dual-modality Augsburg data (`OA 0.8645`, `Macro-F1 0.5627`) versus optical-only (`0.6605`) and SAR-only (`0.7989`), runs in **0.655 ms** median single-sample CPU latency (`float32`), and quantifies calibration under distribution shift honestly.

Together, both checkpoints demonstrate the underlying architectural thesis: **sensor-agnostic, sub-millisecond CPU inference with explicit failure reporting — reproducible on a laptop from public data.**

---

## 2. Verified Evidence Ledger (All Metrics From JSON)

| Gate | Capability / Test | Key Metrics (Exact JSON Values) | Status | Source File |
|---|---|---|---|---|
| **G0** | Pipeline trust (Salinas spatial split, 9-px buffer) | Overfit `1.0000`, shuffle macro-F1 `0.0244`, shared patch px `0`, classes `16/16`; PCA+SVM OA `0.7202`, Tiny CNN OA `0.7340` | **PASS** | `ai/base/results/gate0.json` |
| **G1** | One model, two sensors (`spectral_vit.pt`) | Salinas (204): OA `0.7181`, F1 `0.8098` · Indian Pines (200): OA `0.4658`, F1 `0.4381` | **PASS** | `ai/base/results/gate1.json` |
| **G1-Lat** | `spectral_vit.pt` CPU latency (float32, 100 runs) | 204 bands: `0.502 ms` med (`0.578 ms` p95) · 200 bands: `0.501 ms` med (`0.548 ms` p95) | **MEASURED** | `ai/base/results/spectral_vit_latency.json` |
| **G2** | Self-supervised masked spectral pretraining | Pretrained linear probe OA `0.6709` vs random init `0.5439` (`+0.1270` OA), MSE `0.0304` | **PASS** | `ai/base/results/gate2.json` |
| **G3a** | SAR-only baseline & co-registration (Augsburg) | SAR test OA `0.8211`, F1 `0.4432`; raw FFT co-reg `passed: false` (`shift_px 110.46`) | **HONEST** | `ai/base/results/gate3a.json` |
| **G3c** | Modality-dropout fusion & cloud sweep | 0% cloud OA `0.8645` → 25% `0.8469` → 50% `0.8302` → 75% `0.8141` → 100% (SAR-only) `0.7989` | **PASS** | `ai/base/results/gate3c.json` |
| **G4** | Temperature scaling & reliability (15 bins) | `T = 0.9190`; ECE before `0.0537` → after `0.0636`; fusion `0.8645` > SAR `0.7989` > opt `0.6605` | **HONEST** | `ai/base/results/calibration.json` |
| **PUNE** | Real Indian Sentinel-2 L2A ingest (5 AOIs, 10 m) | `4 measured / 200 imputed` bands (`B02/B03/B04/B08`), cloud `< 0.01%` | **INGESTED** | `ai/base/results/pune.json` |
| **G5** | Change detection (sanity synthetic injection + real pair) | Injected sanity: `R=1.0000`, `P=1.0000`, `coreg=true`; un-injected Pune pair (`pune_khadakwasla` vs `pune_mulshi`): `4096/4096` candidates | **SANITY** | `ai/base/results/change.json` |
| **G6** | Few-shot adaptation (Indian Pines, Ridge, 5 seeds) | 1s `0.262±0.024`, 5s `0.283±0.039`, 10s `0.273±0.039`, 20s `0.334±0.024` | **VARIANCE** | `ai/base/results/fewshot.json` |
| **G7** | Text/OSINT fusion (synthetic public captions) | Text-off ablation: fusion `0.9024` vs text-off `0.8510` (drop `0.0514`); text-only `0.7863` | **ARCH PROOF** | `ai/base/results/text_fusion.json` |
| **G8** | Split-conformal coverage (Augsburg) | `0.80→0.7395`, `0.85→0.7809`, `0.90→0.8508`, `0.95→0.8927` (`all_within_2pct: false`) | **FINDING** | `ai/base/results/conformal.json` |
| **G9** | On-device readiness (dynamic INT8 vs FP32) | FP32 OA `0.8645`, INT8 OA `0.8648` (`+0.0003`); CPU FP32 `0.655 ms`, INT8 `0.974 ms`, MPS `2.196 ms` | **READY** | `ai/base/results/ondevice.json` |
| **G10** | Explainability attention & stability | Optical `0.1096`, SAR `0.3437`; stability `r = 0.9980`; SAR-ablation shifts optical attr to `0.3339` | **PASS** | `ai/base/results/attribution.json` |
| **STAGE** | Cold offline 4-beat demo rehearsal | All 4 beats passed in `3.57s` (under 4-minute target) | **PASS** | `ai/base/results/stage.json` |

---

## 3. Honest Gaps & Failure Ledger (Lead With What Is Not Solved)

Defence reviewers rightly distrust systems that report only wins. Five known gaps are documented openly:

1. **Cross-Cutting Calibration Finding (G3c, G4, G8):** *Temperature scaling and conformal prediction both assume exchangeability; the remote-sensing val→test shift violates it, degrading calibration by 5–6 points. We quantify this rather than tune it away, and treat cross-domain calibration as the central open problem.*
2. **Raw SAR–Optical Co-Registration (G3a):** Naive cross-modal FFT phase correlation on speckled raw SAR vs HSI fails (`shift_px = 110.46`, `passed = false`). Benchmark fusion results rely on Augsburg's pre-aligned arrays; operational scenes require learned or metadata-guided registration.
3. **Few-Shot Sampling Variance (G6):** Even with a regularized `RidgeClassifier(alpha=10.0)` over 5 seeds, `10-shot` (`0.273`) slightly dips below `5-shot` (`0.283`). Small support sets remain high-variance and require spatial/metric priors.
4. **Synthetic Public Text & Injected Change (G5, G7):** Change detection `1.0/1.0` is strictly a **synthetic injection sanity check** (never a capability metric). Text fusion uses **synthetic public captions** and an offline hashed encoder — an architecture proof, not classified OSINT capability.
5. **Edge Speedup & Mobile Hardware (G9):** Dynamic INT8 matches FP32 accuracy (`+0.0003`) but is slower on laptop CPU (`0.974 ms` vs `0.655 ms`) at this compact model size. No mobile or ruggedized embedded device has been benchmarked yet.

---

## 4. Five-Phase DRDO Roadmap

| Phase | Horizon | Technical Scope | Exit Gate |
|---|---|---|---|
| **Phase 1** | Weeks 1–4 | Freeze all gates, benchmark on attached mobile/embedded CPU, replace synthetic captions with real open OSINT feeds | Frozen TRL-4 baseline + real edge latency JSON |
| **Phase 2** | Months 1–3 | Transition to Indian theatre imagery (Sentinel-1/2, Cartosat-class), validate change detection on real historical events (no synthetic injection) | Verified real-event change precision/recall + domain-shift calibration study |
| **Phase 3** | Months 3–6 | Multi-sensor field trial adding UAV EO/SAR; test cross-sensor zero-retraining transfer and learned SAR–optical registration at operational scale | Multi-sensor transfer report + registration error budget |
| **Phase 4** | Months 6–9 | CAIR/DYSL-AI operator integration: air-gapped on-prem stack, RBAC, immutable audit logging, and blind analyst trust study | Analyst triage accuracy & trust calibration report |
| **Phase 5** | Months 9–12 | Ruggedized embedded deployment (Jetson Orin / tactical x86) with documented latency, power, thermal, and accuracy envelope | TRL-6 hardware-in-the-loop qualification dossier |

---

## 5. The Scoped Ask — 6-Month TRL-3/4 → TRL-5 Pilot

Structured as a **CARS / DIA-CoE / TDF-style 6-month engagement** covering Phases 2–3, we request:

1. **Data Access:** Curated Indian multi-sensor EO/SAR imagery (Sentinel-1/2 and Cartosat-class tiles) with real historical change events for non-synthetic validation.
2. **One Target Edge Platform:** Access to one ruggedized embedded target (e.g., Jetson Orin class or tactical x86 box) to replace laptop timings with a verified power/latency/accuracy envelope.
3. **Analyst Time:** One CAIR / DYSL-AI domain analyst for a scoped blind trust study evaluating calibrated accept/reject/escalate triage outputs and attention overlays.

**Explicit Non-Claims:** We do *not* claim battlefield prediction, SOTA leaderboard accuracy, solved raw SAR registration, or clean zero-shot transfer from 204-band airborne HSI to 4-band Sentinel-2.
