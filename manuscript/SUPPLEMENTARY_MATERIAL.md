# Supplementary Material

**Manuscript:** *Mask-Free Motion-Guided Localization Rescues Cross-Hospital Generalization of Frozen 3D MRI Foundation Models: A Locked Multi-Vendor and Reliability Audit*  
**Target Journal:** *Medical Image Analysis*

---

## Supplementary Table S1 — Cryptographic Provenance & Frozen Artifact Hashes

| Artifact | Purpose | Exact Size | SHA-256 Checksum |
|---|---|---:|---|
| `FINAL_COHORT_MANIFEST.csv` | Frozen 470-patient partition manifest | — | `6651b514efbd2a2383c90b56fd10a10a85623f8ee31b4930a59ef297c558b9bc` |
| `checkpoints/Triad-SwinB-SimMIM.pth` | Frozen Triad 3D Swin-B backbone (`18,637,362` params) | — | `d4dd7fcb510b886ac15094ea129cefad5718476935617db158b144f0b6d21922` |
| `checkpoints/cinema_pretrained.safetensors` | Frozen CineMA UKB ConvViT (`89,490,112` SAX params, MIT) | `502,749,000` B | `a841b7e9300d60ea8feb73e3a7d8c60ddedc1d1d49ec1049ebfcfa337c5d5590` |
| `third_party/Triad` | Official Triad repository commit | Git pin | `d05cc1d` |
| `third_party/CineMA` | Official CineMA repository commit | Git pin | `c10daa1d93f0ea28d8b9ad9206b0f673d25805c1` |
| `results/phase_09_7/phase10_frozen_protocol_v3_1.json` | Locked Phase 10 v3.1 confirmatory protocol | Frozen | Verified pre-execution (`pre_execution_verification_v3_1.json`) |
| `configs/phase10_5_q1_strengthening.yaml` | Pre-registered Phase 10.5 protocol (`10.5-v1.0`) | Frozen | Verified via `test_phase10_5_q1_strengthening.py` |

---

## Supplementary Table S2 — Exposure & Upstream Voxel Deduplication Sensitivity Analysis

All primary rankings are invariant when removing upstream public-dataset voxel duplicates and historically inspected scans (`results/phase_10/exposure_sensitivity.csv`):

| Cohort | Evaluation Slice | $N$ | Triad `C05b` BAcc (AUROC) | Triad `C04` BAcc (AUROC) | Triad `A6` Static BAcc (AUROC) |
|---|---|---:|---:|---:|---:|
| `EXT_ACDC_CORE` | Full locked cohort | 90 | **0.6667** (0.8589) | 0.5667 (**0.9067**) | 0.4111 (0.7635) |
| `EXT_ACDC_CORE` | Deduplicated unique (`-1` within-ACDC dup) | 89 | **0.6598** (0.8571) | 0.5594 (**0.9050**) | 0.4134 (0.7581) |
| `EXT_ACDC_CORE` | Phase 4 pixel-untouched slice | 81 | **0.6543** (0.8487) | 0.5556 (**0.9076**) | 0.4198 (0.7604) |
| `EXT_ACDC_CORE` | Untouched & deduplicated | 80 | **0.6467** (0.8466) | 0.5470 (**0.9060**) | 0.4226 (0.7545) |
| `EXT_ACDC_CORE` | Official ACDC testing subset only | 30 | **0.5000** (0.7883) | 0.4333 (**0.8817**) | 0.4000 (0.7333) |
| `TEST_UNSEEN_VENDOR` | Full locked cohort | 54 | **0.5600** (0.7540) | 0.5000 (0.7460) | 0.4767 (0.7453) |
| `TEST_UNSEEN_VENDOR` | Excluding 1 upstream M&Ms DEV duplicate | 53 | **0.5495** (0.7518) | 0.4905 (0.7429) | 0.4762 (0.7418) |
| `TEST_UNSEEN_VENDOR` | Excluding both cross-partition duplicates | 52 | **0.5378** (0.7488) | 0.4833 (0.7398) | 0.4689 (0.7381) |
| `TEST_UNSEEN_VENDOR` | Strict untouched & deduplicated | 42 | **0.5611** (0.7344) | 0.5015 (0.7279) | 0.4648 (0.7191) |

---

## Supplementary Table S3 — Unseen-Vendor Acquisition Profile & Prior Collapse (`TEST_UNSEEN_VENDOR`, $n=54$)

| Vendor (Center) | $N$ | True `NOR/DCM/HCM` | Mean Motion Shift (mm) | Median In-Plane Spacing (mm) | Median Slab Thickness (mm) | `A6` Excess `DCM` Pred (%) | `C05b` Excess `DCM` Pred (%) |
|---|---:|---|---:|---:|---:|---:|---:|
| Vendor C (Center 4, GE) | 16 | `11 / 0 / 5` | 19.63 | 1.4844 | 110.0 | +68.8% | +31.3% |
| Vendor D (Center 5, Canon) | 38 | `14 / 9 / 15` | **40.85** | **0.7955** | 130.0 | +52.6% | +47.4% |

---

## Supplementary Figures

- **Figure S1 (`figures/supplementary/figS1_confusion_matrices.png`):** Normalized confusion matrices across `TEST_SEEN`, `TEST_UNSEEN_VENDOR`, and `EXT_ACDC_CORE` for key locked models.
- **Figure S2 (`figures/supplementary/figS2_calibration_reliability.png`):** Pre- vs. post-`R01` reliability diagrams across seen-vendor, unseen-vendor, and external ACDC cohorts.
- **Figure S3 (`figures/supplementary/figS3_risk_coverage.png`):** Selective prediction risk-coverage curves and frozen DEV $q_{20}$ operating points.
- **Figure S4 (`figures/supplementary/figS4_paired_forest_plots.png`):** Paired bootstrap forest plots ($\Delta\text{BAcc}$ and $\Delta\text{NLL}$ with 95% CIs) for confirmatory (`P01 vs B05`) and exploratory contrasts.
- **Figure S5 (`figures/supplementary/figS5_geometry_and_metadata_collapse.png`):** Complete external collapse of `Metadata_Only_M05` and `Header_Geometry_Only` relative to motion-localized imaging representations.
