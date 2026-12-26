# SentinelFusion — Master Document (v2, detailed)

*One model. Any sensor. Calibrated. On-device. Built on public data.*

SentinelFusion is an open multimodal defence-intelligence stack that fuses optical, hyperspectral, SAR and text into a single calibrated incident-triage decision, served through an operator console. Every number traces to a file in `results/`.

Living document. Append freely. Never type a metric by hand.

## PART I — IDENTITY & DETAIL

### 1.1 What SentinelFusion Is
SentinelFusion (SF) is a research platform and a live demo. Its base model, SF-Base, is a wavelength-agnostic transformer that accepts imagery of any band count — 4-band Sentinel-2, 204-band Salinas, 200-band Indian Pines, dual-pol SAR — without per-sensor retraining. Downstream heads produce a land-cover label, a calibrated confidence, and an operator triage action (accept / reject / escalate).

### 1.2 What It Is Not
- Not a frontier foundation model trained at scale.
- Not a classified or operationally deployed system.
- Not a validated battlefield or counterfactual predictor.
- Not state-of-the-art on any leaderboard.

### 1.3 The Single Claim
> One set of weights ingests optical, hyperspectral and SAR imagery of differing band counts, triages an incident with calibrated confidence, and runs on a laptop — without retraining per sensor.

Each Goal Block below is a test of one clause of that sentence.

### 1.4 Design Principles
- **Evidence over assertion** — a step passes only when a JSON proves it.
- **Honesty over polish** — a failed test is reported, never hidden.
- **One model, many sensors** — band-agnostic by construction.
- **Reproducible on public data** — anyone can rerun every number.
- **Operator-first** — the output is a decision a human can trust, not a raw logit.

## PART II — ARCHITECTURE IN DETAIL

```text
   Sentinel-2 (4)  ─┐
   Salinas (204)   ─┤   ┌──────────────────────────┐
   Indian Pines(200)┤──▶│ Wavelength-conditioned    │
   SAR (dB, 2-pol) ─┤   │ tokenizer                 │──▶ SF-Base ViT ──▶ fusion ──▶ heads
   Text / OSINT    ─┘   │ + modality stems          │        (shared)              │
                        │ + modality dropout        │                              ▼
                        └──────────────────────────┘               ┌───────────────┼───────────────┐
                                                                    ▼               ▼               ▼
                                                              land-cover      calibration      triage
                                                              classifier      (temp scaling)   (accept/reject)
                                                                    │
                                                                    ▼
                                                     Operator Console (FastAPI, real checkpoint)
```

Component detail:
- `sf_base/tokenizer.py` — patch embedding keyed on wavelength, not band index. A 4-band and a 204-band cube map into the same latent space; unused positions are flagged imputed.
- `sf_base/encoder.py` — one shared ViT trunk. Same weights across all sensors (proven at Gate 1).
- `sf_base/heads.py` — classification, calibration (temperature), triage.
- `sf_base/data/` — loaders per dataset, each validated against expected shapes and class counts.
- `api/server.py` — FastAPI; `/api/infer` runs the real checkpoint.
- `console/index.html` — operator UI; zero hardcoded predictions.

## PART III — GOAL BLOCKS

Each block is self-contained: objective, why, inputs, method, deliverables, pass criteria, evidence, errors guarded. Append new blocks in the same format.

### GOAL 0 — Pipeline Trust (Salinas sanity)
- **Objective:** Prove the ML pipeline is correct before trusting any accuracy number.
- **Why:** A model that "scores well" on a leaky pipeline is worthless. Trust must precede performance.
- **Inputs:** Salinas `Salinas_corrected.mat` `(512,217,204)` and `Salinas_gt.mat` `(512,217, 16 classes, 54,129 labeled)`.
- **Method:** per-class spatial split (70/15/15, 9-px buffer) -> PCA+SVM baseline -> 3-layer CNN -> three sanity tests (overfit, shuffle, leakage).
- **Deliverables:** `results/{split_map.png, baseline.json, overfit.json, shuffle.json, leakage.json, gate0.json}`.
- **Pass criteria:** overfit train acc > 0.95; shuffle acc ≈ 1/16; zero shared 9x9 patch pixels; all 16 classes in test.
- **Evidence:** `results/gate0.json` -> `all_passed: true`.
- **Errors guarded:** E1 spatial leakage, E2 undefined macro-F1, E12 overfit-misread.

### GOAL 1 — One Model, Any Sensor (shared ViT)
- **Objective:** One set of weights classifies both 204-band Salinas and 200-band Indian Pines.
- **Why:** This is the core promise. If two sensors need two models, there is no SentinelFusion.
- **Inputs:** Salinas (204) + Indian Pines (200), dual spatial holdouts.
- **Method:** wavelength-conditioned tokenizer feeding the shared ViT; train jointly or sequentially; evaluate each sensor with the same checkpoint.
- **Deliverables:** `results/gate1.json`, `checkpoints/spectral_vit.pt`.
- **Pass criteria:** both sensors classified by one checkpoint; per-sensor OA and macro-F1 reported; no per-sensor retraining.
- **Evidence:** `results/gate1.json`.
- **Errors guarded:** E7 silent sensor transfer, E10 cross-machine nondeterminism.

### GOAL 2 — Self-Supervised Pretraining
- **Objective:** Learn representations from unlabeled scenes via masked reconstruction + modality dropout.
- **Why:** Labels are scarce; unlabeled imagery is abundant. Pretraining is the path to scale without a labeling budget.
- **Inputs:** unlabeled patches from Salinas, Indian Pines, S2 tiles.
- **Method:** mask random patches/bands, reconstruct; evaluate linear-probe vs random init.
- **Deliverables:** `results/gate2.json`, `checkpoints/pretrained_vit.pt`.
- **Pass criteria:** linear-probe accuracy on held-out labels beats random-init by a stated margin.
- **Evidence:** `results/gate2.json`.
- **Errors guarded:** E5 uncalibrated confidence (via better features), E11 imbalance (via balanced sampling).

### GOAL 3a — SAR Modality (Augsburg baseline)
- **Objective:** Add SAR as a first-class input; establish SAR-only and HSI-only baselines before fusion.
- **Why:** Fusion is only meaningful if each modality is benchmarked alone first.
- **Inputs:** Compact Augsburg SAR+HSI (`332x485`, pre-aligned benchmark).
- **Method:** dB normalization for SAR; co-registration attempted and honestly reported; SAR-only OA, HSI-only OA, then naive fusion.
- **Deliverables:** `results/gate3a.json`.
- **Pass criteria:** three baselines reported; co-registration status recorded truthfully (a documented fail is acceptable).
- **Evidence:** `results/gate3a.json`.
- **Errors guarded:** E6 co-registration assumed, E8 dataset-name drift (Augsburg, not MDAS).

### GOAL 3c — Fusion, Calibration, Cloud Robustness
- **Objective:** Fuse modalities, calibrate confidence, and prove graceful degradation under cloud.
- **Why:** Operators need a probability they can trust and a system that fails softly.
- **Inputs:** Augsburg SAR+HSI aligned arrays.
- **Method:** fusion head with modality dropout; temperature scaling fit on validation; cloud-corruption sweep producing a robustness curve.
- **Deliverables:** `results/{gate3c.json, cloud_robustness.png}`, `checkpoints/fusion_augsburg.pt`.
- **Pass criteria:** fusion OA >= best single modality; ECE drops after temperature scaling; SAR-only degrades far less than optical-only as cloud rises.
- **Evidence:** `results/gate3c.json`.
- **Errors guarded:** E5 uncalibrated confidence, E11 imbalance.

### GOAL 4 — Uncertainty & Calibration (headline result)
- **Objective:** Make calibration a first-class, reported outcome — the number the paper leads with.
- **Why:** "The model knows when it doesn't know" is the most persuasive claim to an operator audience.
- **Method:** reliability diagrams, ECE, per-modality attribution.
- **Deliverables:** `results/calibration.json`, `results/reliability_diagram.png`.
- **Pass criteria:** ECE below a stated threshold post-scaling; reliability curve near diagonal.
- **Evidence:** `results/calibration.json`.
- **Errors guarded:** E5.

### GOAL SHIP — Backend + Console (no mocks)
- **Objective:** Serve the real model through a real API and an operator console.
- **Why:** A model nobody can operate is a slide, not a product.
- **Inputs:** `fusion_augsburg.pt`.
- **Method:** FastAPI server; `/api/infer` runs the checkpoint with temperature scaling; console renders map, confidence, and per-modality bars.
- **Deliverables:** `api/server.py`, `console/index.html`, `tests/test_api.py`.
- **Pass criteria:** `/api/infer` returns a probability vector summing to 1 from the model; no hardcoded predictions anywhere.
- **Evidence:** `results/pune.json`, live endpoint.
- **Errors guarded:** E4 mock data.

### GOAL PUNE — India AOI (real Sentinel-2)
- **Objective:** Show real Indian geography, not only foreign benchmarks.
- **Why:** The conference audience is Indian; a Pune overlay makes the story theirs.
- **Inputs:** Copernicus Sentinel-2 L2A tiles, 5 AOIs around Pune, 10 m, B02/B03/B04/B08.
- **Method:** download + GeoTIFF + manifest; band adapter mapping S2 -> tokenizer positions; mark measured vs imputed; overlay endpoint.
- **Deliverables:** `results/pune.json`, `/api/pune/<aoi>/overlay.png`.
- **Pass criteria:** 5 AOIs rendered from real data; clouds handled honestly (skip > 20%, never synthetic fill).
- **Evidence:** `results/pune.json`.
- **Errors guarded:** E7 silent sensor transfer, E3 fabricated metrics.

### GOAL PAPER — Auto-filled Manuscript
- **Objective:** A submission-ready paper whose every number is generated from `results/`.
- **Why:** Manual typing is where fake metrics re-enter.
- **Method:** `build_paper.py` reads JSON -> fills IEEEtran template; missing key -> `[DATA]` + loud failure.
- **Deliverables:** `docs/paper_filled.md`, `docs/figures/`.
- **Pass criteria:** zero hand-typed numbers; every table cell traces to a JSON key.
- **Evidence:** the generated paper itself.
- **Errors guarded:** E3 fabricated metrics.

### GOAL STAGE — Conference Demo
- **Objective:** A four-minute live demo that lands with thousands of people.
- **Why:** The room remembers the moment, not the slide.
- **Beats:** (1) live Pune map on real S2; (2) one model, any sensor across 3 sensors; (3) cloud-out the optical, SAR keeps working with graceful confidence drop; (4) operator console with calibrated accept/reject/escalate.
- **Deliverables:** `docs/slides.md`, `ai/base/scripts/rehearse_stage.py`, `results/stage.json`.
- **Pass criteria:** demo runs cold, offline, in under 4 minutes, no fabricated numbers on screen.
- **Errors guarded:** all — the stage is where every error becomes visible.

### GOAL 5 — Temporal Change Detection
- **Objective:** Detect meaningful change between two dates over the same AOI.
- **Inputs:** two co-registered Sentinel-2 L2A tiles of one AOI (before/after), 10 m.
- **Deliverables:** `results/change.json`, `results/change_triptych.png`, `/api/change/<aoi>`.
- **Evidence:** `results/change.json`.
- **Honest caveat:** without ground-truth change labels this is candidate detection, not validated damage assessment.

### GOAL 6 — Few-Shot AOI Adaptation
- **Objective:** Adapt SF-Base to an unseen site with 1/5/10/20 labelled pixels per class.
- **Deliverables:** `results/fewshot.json` with shot-count curve and confidence bands.
- **Evidence:** `results/fewshot.json`.

### GOAL 7 — Text / OSINT Fusion
- **Objective:** Fuse a short text signal with imagery into one triage score.
- **Deliverables:** `results/text_fusion.json`.
- **Honest caveat:** trained on public text, not classified OSINT.

### GOAL 8 — Conformal Uncertainty
- **Objective:** Distribution-free coverage guarantees via split-conformal calibration.
- **Deliverables:** `results/conformal.json`, `results/conformal_coverage.png`.
- **Evidence:** `results/conformal.json`.

### GOAL 9 — On-Device Deployment
- **Objective:** Dynamic INT8 quantization with measured latency and float-vs-INT8 accuracy delta.
- **Deliverables:** `results/ondevice.json`.
- **Evidence:** `results/ondevice.json`.

### GOAL 10 — Explainability Attribution
- **Objective:** Per-modality attribution with cross-seed stability.
- **Deliverables:** `results/attribution.json`, `results/attribution_overlay.png`.
- **Honest caveat:** saliency is suggestive, not causal — label it "attention," not "evidence."

## PART IV — COMMON MODEL ERRORS & FIXES

| ID | Error | Symptom | Fix | Guard |
|----|-------|---------|-----|-------|
| E1 | Spatial leakage | 0.98 OA that collapses | per-class spatial split, 9-px buffer | overlap test |
| E2 | Undefined macro-F1 | 12 classes untested | stratified holdout | per-class coverage assert |
| E3 | Fabricated metrics | numbers with no run | paper reads JSON only | `[DATA]` on missing key |
| E4 | Mock data | perfect but fake UI | real checkpoint infer | API sums-to-1 test |
| E5 | Uncalibrated confidence | confident & wrong | temperature scaling | ECE pre/post |
| E6 | Untested co-registration | "aligned" but offset | attempt + report honestly | passed flag surfaced |
| E7 | Silent sensor transfer | 204-band on 4-band S2 | band adapter, measured/imputed | console shows per-band status |
| E8 | Dataset-name drift | MDAS vs Augsburg | single ledger source | doc-lint check |
| E9 | Tiny-test optimism | great score, 40 px | report per-class support | star thin classes |
| E10 | Cross-machine drift | M2 != Colab numbers | one seed, one device helper | determinism test |
| E11 | Imbalance ignored | rare classes never predicted | class-weighted loss | per-class recall gate |
| E12 | Overfit misread | 100% train as quality | label it "can it learn" | separate sanity/quality |
| E13 | Hidden failures | all "pass", no numbers | pass = JSON + number | checkpoint requires path |
| E14 | Overclaimed scale | "millions" from thousands | cite manifest counts | scale claim cites file |

## PART V — EVALUATION PROTOCOL
1. Split before anything; fit nothing on test.
2. Per-class spatial holdout, 9-px buffer, all classes covered.
3. Baselines first: PCA+SVM -> SAR-only -> HSI-only -> fusion.
4. Report OA and macro-F1 and per-class support.
5. Calibrate on validation; report ECE before/after.
6. Every table generated by `build_paper.py` from JSON.

## PART VI — WHAT WE WILL NOT CLAIM
- No battlefield or counterfactual prediction.
- No state-of-the-art on any benchmark.
- No clean transfer from Salinas to 4-band S2.
- No solved SAR-optical co-registration on raw scenes.
- Yes: one model, any band count, calibrated, on-device, reproducible on public data.

## PART VII — GOVERNANCE
- Per session: read `CHECKPOINT.md`; one step; <=3 files per checkpoint; numbers from JSON; stop on failed test.
- Commit: `gate<N>(<step>): <what> -- <pass/fail>`
- Stop rule: 90% context -> write `CHECKPOINT.md`.
- Device: `cuda > mps > cpu`, float32, single seed.

## PART VIII — TIMELINE

| Window | Work | Gate | Status |
|--------|------|------|--------|
| Dec 23-26 | Salinas sanity, split, baselines, tests | G0 | Done |
| Dec 27-30 | Wavelength tokenizer + ViT, 2 sensors | G1 | Done |
| Dec 31-Jan 4 | SAR on Augsburg, dB, co-reg, baselines | G3a | Done |
| Jan 5-8 | Fusion, dropout, cloud curve, calibration | G3c | Done |
| Jan 9-11 | Backend + console, real API | Ship | Done |
| Jan 12 | Pune AOI from Copernicus | Pune | Done |
| Jan 13 | Paper fill, figures | Paper | Done |
| Jan 14 | Rehearsal x3, freeze | Stage | Pending |
| Jan 15 | Present | — | — |

## PART IX — EXTENSION SLOTS
- G2 masked pretraining
- Text/OSINT fusion head
- On-device INT8 quantization + latency
- Knowledge graph of incidents
- Reliability diagram gallery

*SentinelFusion — built from scratch, verified at every gate, honest about every gap.*
