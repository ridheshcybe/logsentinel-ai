---
title: SentinelFusion
emoji: 🛰️
colorFrom: blue
colorTo: slate
sdk: docker
app_port: 7860
pinned: false
short_description: Wavelength-conditioned EO/SAR fusion with calibrated triage
---

# SentinelFusion

*One model. Any sensor. Calibrated. On-device. Built on public data.*

SentinelFusion is an open, unclassified TRL-3/4 multimodal remote-sensing intelligence prototype featuring:
- **Shared `SpectralViT` (`spectral_vit.pt`)**: Wavelength-conditioned Fourier tokenization classifying 204-band Salinas and 200-band Indian Pines with zero per-sensor retraining at sub-millisecond CPU latency.
- **Modality-Dropout Fusion (`fusion_augsburg.pt`)**: Optical + SAR fusion with graceful fallback under 100% cloud cover and explicit reporting of val→test calibration shift.
- **Multi-Role C4ISR Console**: **Soldier**, **Analyst**, **Director**, and **Technical Support** views, live global feed + **95-day `.ZIP` threat evidence archiving**, offline NLP Q&A (`/api/nlp/ask`), and 9 injectable test scenarios.

All benchmark numbers are auto-populated from `ai/base/results/*.json`.
