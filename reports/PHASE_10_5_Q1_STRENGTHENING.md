# Phase 10.5 — Q1 Strengthening & Diagnostic Extension Report

**Project:** Triad-Reliability-AI (Project 25 | Team 17)  
**Date:** 2026-12-25  
**Protocol Config:** [configs/phase10_5_q1_strengthening.yaml](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/configs/phase10_5_q1_strengthening.yaml) (`v10.5-v1.0`)  
**Governance Lock:** Locked Phase 10 v3.1 confirmatory results ([reports/PHASE_10_EXTERNAL_VALIDATION.md](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/reports/PHASE_10_EXTERNAL_VALIDATION.md), `results/phase_10/`) were **never modified, retrained, or re-tuned**.  
**AI-Assisted Disclosure:** AI-assisted implementation and execution were authorized by the researcher and verified via automated pytest behavioral assertions, SHA-256 checksums, and reproducible artifacts.

---

## 1. Phase Objective

Address the four highest-priority Q1 peer-review questions (*Medical Image Analysis* / *IEEE TMI* / *npj Digital Medicine* / *Radiology: AI*) without violating the locked confirmatory integrity of Phase 10:

1. **WP1 — Mechanistic Explanation (Diagnostic):** Quantify *why* static centered `160 mm` cropping (`A6`) collapsed externally while mask-free 4D cine motion-guided ROI + `SpatialStd` (`C05b`/`C04`) generalized, and decompose the unseen-vendor (`Canon`/`GE`) miscalibration & `DCM` prior shift.
2. **WP2 — Representation-Space OOD Detection (`R02`, Exploratory Post-Phase-10 Diagnostic):** Test whether frozen feature-space OOD detectors (`Mahalanobis`, `Cosine k-NN`, `PCA Subspace Residual`, fitted strictly on `DEV_SEEN_POOL`) rescue novel-pathology OOD detection where Softmax OOD failed.
3. **WP3 — Limited-Label Scarcity Curve (`E04`):** Quantify external generalization across `10%` (~12 pts/fold), `25%` (~29), `50%` (~58), and `100%` (~116) labeled `DEV_SEEN_POOL` budgets (`3` stratified sub-draws × `4` frozen outer folds).
4. **WP4 — Domain-Specific Cardiac FM Reference (`J01`: Frozen `CineMA`):** Evaluate the official 2026 UK Biobank cardiac foundation model (`mathpluscode/CineMA`, `74,916` CMR pretraining studies, `89,490,112` SAX ConvViT encoder params, MIT license, `0%` M&Ms/ACDC overlap) under the **exact same mask-free 4D cine motion-guided ROI, frozen splits, nested L2 linear probe, and DEV-only `R01` calibration**.

---

## 2. New Tasks Completed & Verified Artifacts

| Work Package | Script | Primary Evidence Artifacts |
|---|---|---|
| **WP1 Mechanistic Audit** | [scripts/phase10_5_wp1_mechanistic.py](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/scripts/phase10_5_wp1_mechanistic.py) | `results/phase_10_5/wp1_mechanistic/{roi_shift_and_geometry_summary,per_patient_rescue_analysis,unseen_vendor_error_decomposition,unseen_vendor_cohort_profile,feature_domain_shift_metrics}.csv` |
| **WP2 Feature-Space OOD (`R02`)** | [scripts/phase10_5_wp2_feature_ood.py](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/scripts/phase10_5_wp2_feature_ood.py) | `results/phase_10_5/wp2_feature_ood/feature_space_ood_results_{triad,cinema}.csv`, `feature_space_ood_by_pathology_triad.csv` |
| **WP3 Limited-Label Curve (`E04`)** | [scripts/phase10_5_wp3_limited_labels.py](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/scripts/phase10_5_wp3_limited_labels.py) | `results/phase_10_5/wp3_limited_labels/e04_limited_label_summary_{triad,cinema}.csv` |
| **WP4 Frozen `CineMA` (`J01`)** | [scripts/phase10_5_wp4_cinema_j01.py](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/scripts/phase10_5_wp4_cinema_j01.py) | `third_party/CineMA` (`c10daa1d`), `checkpoints/cinema_pretrained.safetensors` (`502,749,000` B, SHA-256 `a841b7e9...5590`), `results/phase_10_5/wp4_cinema_j01/{cinema_j01_classification_results,cinema_vs_triad_paired_stats,cinema_j01_softmax_ood_results}.csv` |
| **Figures & Tests** | [scripts/generate_phase10_5_figures.py](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/scripts/generate_phase10_5_figures.py), [tests/test_phase10_5_q1_strengthening.py](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/tests/test_phase10_5_q1_strengthening.py) | `figures/phase_10_5/fig01..fig05` (300 DPI PNG + vector SVG = 10 files) |

---

## 3. Actual Execution Results & Major New Q1 Scientific Findings

### 3.1 WP4 (`J01`): Generalist Frozen Triad (`0` CMR Pretraining, `18.6M`) vs. Domain-Specific Frozen `CineMA` (`74,916` UKB CMR, `89.5M`)

All 470 eligible patients (`940` ED/ES volumes) were extracted through frozen `CineMA` SAX ConvViT (`89,490,112` params, `0` trainable, `5,440.96 s` wall time on CPU FP32, peak RSS `306 MB` coordinator, `0` NaN/Inf, `reload_max_abs_diff = 0.0`) using our exact mask-free 4D cine motion-guided ROI mapped to `CineMA`'s native `(1.0, 1.0, 10.0) mm` / `(192, 192, 16)` geometry and `[0.95, 99.5]` intensity normalization.

| Model (All R01-Calibrated, Frozen Encoders, Mask-Free) | `DEV_SEEN_POOL` OOF BAcc (AUROC) | `TEST_SEEN` (`n=49`) BAcc (AUROC) | `TEST_UNSEEN_VENDOR` (`n=54`) BAcc (AUROC \| ECE) | **`EXT_ACDC_CORE` (`n=90`) BAcc `[95% CI]` (AUROC \| NLL \| ECE)** |
|---|---:|---:|---:|---:|
| **Triad `C01_GAP` (Coarse 256 mm, `18.6M`)** | 0.5112 (0.7030) | 0.5899 (0.8252) | 0.4767 (0.7003 \| 0.2880) | 0.3111 `[0.222, 0.400]` (0.5452 \| 1.1306 \| 0.1762) |
| **Triad `A6_Mid160_GAP_STD` (Static 160 mm)** | 0.6516 (0.8195) | 0.4788 (0.7721) | 0.4767 (0.7453 \| 0.3321) | 0.4111 `[0.333, 0.489]` (0.7635 \| 1.1059 \| 0.2116) |
| **Triad `C04_ROI_STD` (Motion 160 mm, `4,464`-d)** | 0.6091 (0.7805) | 0.6085 (0.8071) | 0.5000 (0.7460 \| 0.2658) | 0.5667 `[0.489, 0.644]` (**0.9067** \| 0.8487 \| 0.1546) |
| **Triad `C05b_ROI_GAP_STD` (Motion 160 mm, `8,928`-d)** | 0.5817 (0.7798) | 0.6521 (0.8236) | 0.5600 (**0.7540** \| 0.2892) | **0.6667 `[0.578, 0.756]`** (**0.8589** \| **0.8274** \| 0.1619) |
| `CineMA_motion192_GAP` (`89.5M`, UKB 75k) | 0.6099 (0.8234) | **0.7011** (0.8235) | 0.5367 (0.6914 \| 0.1488) | 0.4556 `[0.389, 0.522]` (0.7741 \| 1.0903 \| 0.2224) |
| `CineMA_motion192_CLS_GAP` (`89.5M`, UKB 75k) | 0.6431 (0.8301) | 0.6151 (0.8299) | 0.5467 (0.7608 \| **0.1409**) | 0.4778 `[0.389, 0.567]` (0.7585 \| 0.9907 \| 0.1134) |
| `CineMA_motion192_GAP_STD` (`89.5M`, UKB 75k) | **0.6764 (0.8555)** | 0.6601 (**0.8618**) | **0.6033** (0.7217 \| 0.2414) | 0.4000 `[0.344, 0.456]` (0.7893 \| 1.0822 \| 0.2706) |

**Paired Statistical Verification (`EXT_ACDC_CORE`, `n = 90`, Holm–Bonferroni across 9 CineMA-vs-Triad contrasts):**
- **Triad `C05b` vs. Frozen `CineMA_motion192_GAP_STD`:** ΔBAcc = **`+0.2667`** (`95% CI [+0.1667, +0.3667]`), ΔAUROC = `+0.0696`, discordant `28` vs `4`, **Holm McNemar `p = 0.000171`**, **Holm Wilcoxon NLL `p = 0.00792`**.
- **Triad `C04` vs. Frozen `CineMA_motion192_GAP_STD`:** ΔBAcc = **`+0.1667`** (`95% CI [+0.0667, +0.2667]`), ΔAUROC = **`+0.1174`** (`0.9067 vs 0.7893`), discordant `19` vs `4`, **Holm McNemar `p = 0.0185`**, **Holm Wilcoxon NLL `p = 0.00362`**.
- **Triad `C05b` vs. Frozen `CineMA_motion192_CLS_GAP`:** ΔBAcc = **`+0.1889`** (`95% CI [+0.0778, +0.3000]`), ΔAUROC = `+0.1004`, discordant `23` vs `6`, **Holm McNemar `p = 0.0185`**.
- On `TEST_SEEN` (`p_raw >= 0.549`) and `TEST_UNSEEN_VENDOR` (`p_raw >= 0.167`), Triad `C05b` and Frozen `CineMA` were statistically indistinguishable.
- **Root Cause of Frozen `CineMA` Cross-Hospital Collapse:** Despite strong M&Ms DEV (`0.6764`) and retained ACDC ranking (`0.7893` AUROC), `CineMA_motion192_GAP_STD` suffered catastrophic **DCM prior collapse** on ACDC, predicting **`77/90` (85.6%)** of balanced external ACDC patients as `DCM` (`[2 NOR, 77 DCM, 11 HCM]`; `CineMA_CLS_GAP`: `52/90 = 57.8%` `DCM`). Pretraining solely on homogeneous 1.5T Siemens Aera UK Biobank scans makes frozen `CineMA` probes highly sensitive to DEV M&Ms scanner/center confounding (`Center 3 = 100% DCM`), whereas organ-agnostic 3D `Triad` (`4.8×` smaller, `0` cardiac pretraining) + motion-localized `SpatialStd` maintains balanced cross-hospital decision boundaries!

---

### 3.2 WP1: Mechanistic Explanation of ROI Rescue & Unseen-Vendor Shift

1. **Severe Cardiac Off-Centering on Unseen Vendor D (Canon, Center 5):**
   - `DEV_SEEN_POOL` mean motion-ROI shift from geometric center: `20.66 mm` (`17.4%` > 30 mm).
   - `TEST_UNSEEN_VENDOR` (`n=54`) jumped to **`34.56 mm`** (median `36.40 mm`, max `74.69 mm`, **`62.96%` > 30 mm**, Mann–Whitney `p < 1e-6`), driven by **Vendor D (Center 5, `n=38`)**: mean shift **`40.85 mm`**, median in-plane zoom `0.7955 mm`, slab `130 mm`.
   - On `TEST_UNSEEN_VENDOR`, `C05b` rescued `7` patients vs `1` harmed over static `A6` (`net +6`), with rescued patients averaging `30.33 mm` shift vs `14.92 mm` for harmed (`+14.81 pp` accuracy gain in high-shift cases).
2. **Per-Patient External ACDC Rescues & Feature-Space Domain Shift Reduction:**
   - On `EXT_ACDC_CORE`, `C05b` delivered **`30` rescues vs `7` harms (`net +23/90`)** over static `A6` and **`43` rescues vs `11` harms (`net +32/90`)** over coarse `C01`.
   - Representation-level centroid RMS z-shift from DEV dropped from `0.8407` (`C01`) to `0.6375–0.6659` (`C04`/`C05b`) on `EXT_ACDC_CORE`, and by **38%** (`0.4651 → 0.2894`) for `C04` on `TEST_UNSEEN_VENDOR`.
3. **Unseen-Vendor DCM False-Positive Collapse:**
   - Vendor C (`Center 4`, `n=16`) contains **`0` true `DCM`** patients (`11 NOR, 5 HCM`), yet `C01`/`A6` predicted `DCM` on `56.3%–68.8%` of Vendor C patients (`+55.6%` to `+57.4%` excess across all 54 unseen-vendor cases). `C05b` reduced overall excess `DCM` bias to `+42.6%` (`+31.3%` on Vendor C), though unseen-vendor calibration (`ECE 0.24–0.33`) remained degraded across **both** `Triad` and `CineMA`.

---

### 3.3 WP2 (`R02`, Exploratory Post-Phase-10): Feature-Space OOD Dissociation

| Representation | OOD Method (DEV-Only Fit) | M&Ms Matched (`TEST_SEEN` vs `OOD_MNMS_62`) AUROC `[95% CI]` (FPR95) | ACDC Matched (`EXT_ACDC` vs `OOD_ACDC_60`) AUROC `[95% CI]` (FPR95 \| DEV-q80 Rej) |
|---|---|---:|---:|
| Triad `C04_ROI_STD` | Softmax Entropy (`R01`) | 0.4852 `[0.376, 0.595]` (0.918) | 0.5517 `[0.459, 0.643]` (0.789 \| N/A) |
| Triad `C04_ROI_STD` | **Cosine k-NN (`k=10`)** | **0.6399 `[0.533, 0.740]`** (0.837) | 0.4339 `[0.344, 0.529]` (0.967 \| 1.000) |
| Triad `C05b_ROI_GAP_STD` | Softmax Entropy (`R01`) | 0.4427 `[0.333, 0.551]` (0.918) | **0.5974 `[0.508, 0.689]`** (0.789 \| N/A) |
| Triad `C05b_ROI_GAP_STD` | **PCA Subspace Residual** | **0.6165 `[0.507, 0.719]`** (0.878) | 0.4385 `[0.348, 0.531]` (0.922 \| 1.000) |
| `CineMA_motion192_GAP_STD` | Softmax Entropy (`R01`) | 0.4427 (0.939) | 0.5452 (0.911 \| N/A) |
| `CineMA_motion192_GAP_STD` | **PCA Subspace Residual** | **0.7166 `[0.609, 0.815]`** (**0.735**) | **0.6789 `[0.591, 0.763]`** (**0.756** \| **1.000**) |

**Core Safety Finding ("Covariate Shift Swamps Semantic OOD Thresholds"):**
1. **Softmax OOD fails universally** across both generalist `Triad` (`0.42–0.60`) and 75K-study cardiac `CineMA` (`0.42–0.55`).
2. **Feature-space `PCA Subspace Residual` / `Cosine k-NN`** lifts in-domain M&Ms OOD by **`+15 to +27 pp`** (`Triad C04`: `0.640`; `CineMA`: `0.717`), with strongest gains on `ARV` (`0.695`) and `Other` (`0.722`) while morphological mimics (`HHD` mimicking `HCM`: `0.48–0.58`) remain hard.
3. Under **external hospital shift (`ACDC`)**, `CineMA` `PCA Subspace Residual` preserves modest ranking (`0.679`), whereas `Triad` feature-space distances collapse (`0.39–0.52`). Crucially, **for BOTH `Triad` and `CineMA`, DEV-fitted `q80` operating thresholds saturate at `91.7%–100%` rejection on external ACDC** because hospital covariate shift overwhelms the DEV manifold!

---

### 3.4 WP3 (`E04`): Limited-Label Scarcity Curve (`10%–100%` DEV Labels)

External `EXT_ACDC_CORE` (`n = 90`) R01-Calibrated Balanced Accuracy across `3` stratified sub-draws × `4` frozen outer folds (`789.58 s` Triad + `CineMA` run):

| Representation | `10%` (~12 pts/fold) | `25%` (~29 pts/fold) | `50%` (~58 pts/fold) | `100%` (~116 pts/fold) | Scaling Behavior on External ACDC |
|---|---:|---:|---:|---:|---|
| Triad `C01_GAP_4464` | 0.3444 | 0.3259 | 0.3259 | 0.3000 | **Negative scaling** (overfits coarse FOV shortcuts) |
| Triad `A6_Mid160_GAP_STD` | 0.3815 | 0.4703 | 0.4852 | 0.4000 | **Negative scaling `50%→100%`** (`DEV` jumps `0.53→0.68`, ACDC drops `-8.5 pp`) |
| `CineMA_motion192_GAP_STD` | 0.3297 | 0.3889 | 0.3630 | 0.4000 | **Stalled / prior-collapsed** (`DEV` `0.47→0.68`, ACDC stays `≤0.40`) |
| Triad `C04_ROI_STD_4464` | 0.3926 | 0.4296 | **0.6222** | 0.5778 | **Strong positive external scaling** |
| **Triad `C05b_ROI_GAP_STD`** | **0.4408** | **0.4741** | 0.6111 | **0.6667** | **Monotonic positive scaling** (`10%` beats `100%` `A6`/`C01`/`CineMA`!) |

---

## 4. Issues Discovered & Resolved

- Fixed column-name alignment (`cohort`, `calibration_state`, `ece_15`) between Phase 10 and Phase 10.5 plotting/testing scripts.
- Loaded `third_party/CineMA` (`c10daa1d`) with an in-memory `omegaconf` shim without modifying `.venv` or `third_party/CineMA`, verifying exact checkpoint SHA-256 (`a841b7e9...5590`), `0` missing/unexpected weights, and `0` trainable encoder parameters (`89,490,112` frozen).
- Verified RAM-safe 2-worker CPU execution (`peak_rss = 306 MB` coordinator, ~2 GB total workers) with 100% atomic patient shards across all 470 patients.

---

## 5. Remaining Limitations (Transparent Q1 Reporting)

1. `CineMA` was evaluated as a **frozen UKB-pretrained linear probe** (`J01`, matching Triad's frozen compute budget), not full 800-epoch end-to-end fine-tuning (which requires multi-GPU clusters and GT-LV crops in the original paper).
2. WP2 feature-space OOD (`R02`) is explicitly demarcated as a **post-Phase-10 exploratory diagnostic analysis** rather than part of the locked Phase 10 confirmatory protocol `v3.1`.
3. Kaggle T4 GPU acceleration remains optional and explicitly **UNVERIFIED** (all 470-patient extractions and evaluations completed reproducibly on CPU FP32).

---

## 6. Acceptance Decision & Exact Next Action

- **Phase 10.5 Acceptance Decision:** **PASS (`READY FOR Q1 MANUSCRIPT DRAFTING — PHASE 11`)**
- **Exact Next Action:** Proceed directly to **Phase 11 (Q1 Manuscript Drafting, CLAIM 2024 & TRIPOD+AI Compliance Checklist, and Public Reproducibility Release Package)** targeting *Medical Image Analysis* (primary) or *npj Digital Medicine* / *Radiology: Artificial Intelligence*.
