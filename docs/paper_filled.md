# SentinelFusion — Wavelength-Conditioned Optical/SAR Fusion Evaluation

## 1. Gate 0 — Pipeline Verification (Salinas)

| Check | Passed | Key Evidence |
|---|---|---|
| Overfit (200 pixels, 300 steps) | true | train_acc=1.0000 |
| Shuffle (permuted train labels) | true | test_acc=0.2421, majority=0.2421, macro_f1=0.0244 |
| Leakage (per-class spatial split) | true | shared_patch_pixels=0, classes=16 |

- **Gate 0 verdict (`all_passed`):** true
- **RBF-SVM baseline (`baseline.json`):** train_oa=0.9287, test_oa=0.7202, test_macro_f1=0.7847
- **TinyCNN test OA (`gate0.json`):** 0.7340

![Salinas Per-Class Spatial Split](figures/salinas_split.png)

## 2. Gate 1 — Shared Wavelength-Conditioned SpectralViT

| Dataset | Bands | n_train | n_test | Test OA | Macro-F1 |
|---|---|---|---|---|---|
| Salinas | 204 | 30802 | 8761 | 0.7181 | 0.8098 |
| Indian Pines | 200 | 7168 | 3081 | 0.4658 | 0.4381 |

## 3. Gate 3a — Augsburg SAR Baseline

- **SAR shape:** [332, 485, 4]
- **HSI shape:** [332, 485, 180]
- **n_train / n_test:** 761 / 77533
- **Co-registration check passed:** false (shift_px=110.4627)
- **SAR-only RBF-SVM:** train_oa=0.8528, test_oa=0.8211, macro_f1=0.4432

## 4. Gate 3c — Multimodal Fusion, Calibration, and Cloud Robustness

- **Temperature:** 0.9190
- **ECE (before / after temperature scaling):** 0.0537 / 0.0636

| Optical Cloud Occlusion | Test OA | Macro-F1 |
|---|---|---|
| 0% | 0.8645 | 0.5627 |
| 25% | 0.8469 | 0.5199 |
| 50% | 0.8302 | 0.4839 |
| 75% | 0.8141 | 0.4493 |
| 100% | 0.7989 | 0.4176 |

![Augsburg Cloud Robustness](figures/cloud_robustness.png)

## 5. Pune AOI — Real Copernicus Sentinel-2 L2A (10m)

- **Source:** Copernicus Sentinel-2 L2A (Element84 Earth Search STAC)
- **Spectral adapter:** 4 bands measured by Sentinel-2 10m (B02,B03,B04,B08); 200 hyperspectral positions imputed/absent.
- **Measured / Imputed positions:** 4 / 200

| AOI ID | Status | Date | Cloud % | Mean Confidence |
|---|---|---|---|---|
| pune_khadakwasla | ingested | 2024-11-19 | 0.0001 | 0.7535 |
| pune_hinjewadi | ingested | 2024-11-19 | 0.0001 | 0.7861 |
| pune_lohegaon | ingested | 2024-11-19 | 0.0001 | 0.7948 |
| pune_mulshi | ingested | 2024-11-19 | 0.0001 | 0.7296 |
| pune_chakan | ingested | 2024-11-19 | 0.0001 | 0.7948 |
