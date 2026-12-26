# SentinelFusion — Wavelength-Conditioned Optical/SAR Fusion Evaluation

## 1. Gate 0 — Pipeline Verification (Salinas)

| Check | Passed | Key Evidence |
|---|---|---|
| Overfit (200 pixels, 300 steps) | true | train_acc=1.000000 |
| Shuffle (permuted train labels) | true | test_acc=0.242096, majority=0.242096, macro_f1=0.024364 |
| Leakage (per-class spatial split) | true | shared_patch_pixels=0, classes=16 |

- **Gate 0 verdict (`all_passed`):** true
- **RBF-SVM baseline (`baseline.json`):** train_oa=0.928738, test_oa=0.720237, test_macro_f1=0.784715
- **TinyCNN test OA (`gate0.json`):** 0.734049

![Salinas Per-Class Spatial Split](figures/salinas_split.png)

## 2. Gate 1 — Shared Wavelength-Conditioned SpectralViT

| Dataset | Bands | n_train | n_test | Test OA | Macro-F1 |
|---|---|---|---|---|---|
| Salinas | 204 | 30802 | 8761 | 0.718069 | 0.809797 |
| Indian Pines | 200 | 7168 | 3081 | 0.465758 | 0.438060 |

## 3. Gate 3a — Augsburg SAR Baseline

- **SAR shape:** [332, 485, 4]
- **HSI shape:** [332, 485, 180]
- **n_train / n_test:** 761 / 77533
- **Co-registration check passed:** false (shift_px=110.462663)
- **SAR-only RBF-SVM:** train_oa=0.852825, test_oa=0.821057, macro_f1=0.443178

## 4. Gate 3c — Multimodal Fusion, Calibration, and Cloud Robustness

- **Temperature:** 0.919035
- **ECE (before / after temperature scaling):** 0.053732 / 0.063600

| Optical Cloud Occlusion | Test OA | Macro-F1 |
|---|---|---|
| 0% | 0.864471 | 0.562732 |
| 25% | 0.846865 | 0.519883 |
| 50% | 0.830214 | 0.483937 |
| 75% | 0.814105 | 0.449298 |
| 100% | 0.798899 | 0.417633 |

![Augsburg Cloud Robustness](figures/cloud_robustness.png)

## 5. Pune AOI — Real Copernicus Sentinel-2 L2A (10m)

- **Source:** Copernicus Sentinel-2 L2A (Element84 Earth Search STAC)
- **Spectral adapter:** 4 bands measured by Sentinel-2 10m (B02,B03,B04,B08); 200 hyperspectral positions imputed/absent.
- **Measured / Imputed positions:** 4 / 200

| AOI ID | Status | Date | Cloud % | Mean Confidence |
|---|---|---|---|---|
| pune_khadakwasla | ingested | 2024-11-19 | 0.000070 | 0.753473 |
| pune_hinjewadi | ingested | 2024-11-19 | 0.000070 | 0.786129 |
| pune_lohegaon | ingested | 2024-11-19 | 0.000070 | 0.794755 |
| pune_mulshi | ingested | 2024-11-19 | 0.000070 | 0.729634 |
| pune_chakan | ingested | 2024-11-19 | 0.000070 | 0.794846 |
