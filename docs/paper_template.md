# SentinelFusion — Wavelength-Conditioned Optical/SAR Fusion Evaluation

## 1. Gate 0 — Pipeline Verification (Salinas)

| Check | Passed | Key Evidence |
|---|---|---|
| Overfit (200 pixels, 300 steps) | {{gate0.json:overfit.passed}} | train_acc={{gate0.json:overfit.evidence.train_acc}} |
| Shuffle (permuted train labels) | {{gate0.json:shuffle.passed}} | test_acc={{gate0.json:shuffle.evidence.test_acc}}, majority={{gate0.json:shuffle.evidence.majority_class_freq}}, macro_f1={{gate0.json:shuffle.evidence.test_macro_f1}} |
| Leakage (per-class spatial split) | {{gate0.json:leakage.passed}} | shared_patch_pixels={{gate0.json:leakage.evidence.shared_patch_pixels}}, classes={{gate0.json:leakage.evidence.classes_covered}} |

- **Gate 0 verdict (`all_passed`):** {{gate0.json:all_passed}}
- **RBF-SVM baseline (`baseline.json`):** train_oa={{baseline.json:train_oa}}, test_oa={{baseline.json:test_oa}}, test_macro_f1={{baseline.json:test_macro_f1}}
- **TinyCNN test OA (`gate0.json`):** {{gate0.json:cnn_oa}}

![Salinas Per-Class Spatial Split](figures/salinas_split.png)

## 2. Gate 1 — Shared Wavelength-Conditioned SpectralViT

| Dataset | Bands | n_train | n_test | Test OA | Macro-F1 |
|---|---|---|---|---|---|
| Salinas | {{gate1.json:salinas.num_bands}} | {{gate1.json:salinas.n_train}} | {{gate1.json:salinas.n_test}} | {{gate1.json:salinas.test_oa}} | {{gate1.json:salinas.test_macro_f1}} |
| Indian Pines | {{gate1.json:indian_pines.num_bands}} | {{gate1.json:indian_pines.n_train}} | {{gate1.json:indian_pines.n_test}} | {{gate1.json:indian_pines.test_oa}} | {{gate1.json:indian_pines.test_macro_f1}} |

## 3. Gate 3a — Augsburg SAR Baseline

- **SAR shape:** {{gate3a.json:sar_shape}}
- **HSI shape:** {{gate3a.json:hsi_shape}}
- **n_train / n_test:** {{gate3a.json:n_train}} / {{gate3a.json:n_test}}
- **Co-registration check passed:** {{gate3a.json:coregistration.passed}} (shift_px={{gate3a.json:coregistration.shift_px}})
- **SAR-only RBF-SVM:** train_oa={{gate3a.json:sar_train_oa}}, test_oa={{gate3a.json:sar_test_oa}}, macro_f1={{gate3a.json:sar_test_macro_f1}}

## 4. Gate 3c — Multimodal Fusion, Calibration, and Cloud Robustness

- **Temperature:** {{gate3c.json:temperature}}
- **ECE (before / after temperature scaling):** {{gate3c.json:ece_before}} / {{gate3c.json:ece_after}}

| Optical Cloud Occlusion | Test OA | Macro-F1 |
|---|---|---|
| 0% | {{gate3c.json:cloud_robustness_curve.0.oa}} | {{gate3c.json:cloud_robustness_curve.0.macro_f1}} |
| 25% | {{gate3c.json:cloud_robustness_curve.1.oa}} | {{gate3c.json:cloud_robustness_curve.1.macro_f1}} |
| 50% | {{gate3c.json:cloud_robustness_curve.2.oa}} | {{gate3c.json:cloud_robustness_curve.2.macro_f1}} |
| 75% | {{gate3c.json:cloud_robustness_curve.3.oa}} | {{gate3c.json:cloud_robustness_curve.3.macro_f1}} |
| 100% | {{gate3c.json:cloud_robustness_curve.4.oa}} | {{gate3c.json:cloud_robustness_curve.4.macro_f1}} |

![Augsburg Cloud Robustness](figures/cloud_robustness.png)

## 5. Pune AOI — Real Copernicus Sentinel-2 L2A (10m)

- **Source:** {{pune.json:source}}
- **Spectral adapter:** {{pune.json:spectral_mapping.note}}
- **Measured / Imputed positions:** {{pune.json:spectral_mapping.measured_count}} / {{pune.json:spectral_mapping.imputed_count}}

| AOI ID | Status | Date | Cloud % | Mean Confidence |
|---|---|---|---|---|
| {{pune.json:aois.0.aoi_id}} | {{pune.json:aois.0.status}} | {{pune.json:aois.0.date}} | {{pune.json:aois.0.cloud_cover}} | {{pune.json:aois.0.inference.mean_confidence}} |
| {{pune.json:aois.1.aoi_id}} | {{pune.json:aois.1.status}} | {{pune.json:aois.1.date}} | {{pune.json:aois.1.cloud_cover}} | {{pune.json:aois.1.inference.mean_confidence}} |
| {{pune.json:aois.2.aoi_id}} | {{pune.json:aois.2.status}} | {{pune.json:aois.2.date}} | {{pune.json:aois.2.cloud_cover}} | {{pune.json:aois.2.inference.mean_confidence}} |
| {{pune.json:aois.3.aoi_id}} | {{pune.json:aois.3.status}} | {{pune.json:aois.3.date}} | {{pune.json:aois.3.cloud_cover}} | {{pune.json:aois.3.inference.mean_confidence}} |
| {{pune.json:aois.4.aoi_id}} | {{pune.json:aois.4.status}} | {{pune.json:aois.4.date}} | {{pune.json:aois.4.cloud_cover}} | {{pune.json:aois.4.inference.mean_confidence}} |
