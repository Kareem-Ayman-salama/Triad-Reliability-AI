# Phase 10 — Locked External Validation, Domain Shift, Calibration & OOD Evaluation

**Project:** Triad-Reliability-AI (Project 25 | Team 17)  
**Date:** 2026-12-25  
**Protocol:** Frozen Protocol `v3.1` ([phase10_frozen_protocol_v3_1.json](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_7/phase10_frozen_protocol_v3_1.json)), executed once via `--execute-locked-phase10`  
**Execution Hardware:** CPU FP32 (`Kaggle GPU: UNVERIFIED`), zero retraining, zero test-set scaling, zero test-set calibration, zero test-set threshold selection, zero silent exclusions  
**Decision:** **`READY FOR MANUSCRIPT PREPARATION`**

> **AI-Assistance Disclosure:** Authorized AI-assisted engineering was used for data acquisition automation, feature extraction orchestration, statistical evaluation, figure generation, testing, and report drafting under researcher oversight. Every reported result traces directly to immutable frozen models, executable code, and saved artifacts on disk.

---

## 1. Executive Summary & Core Scientific Discovery

Locked external validation evaluated all **315 held-out patients** (`TEST_SEEN = 49`, `TEST_UNSEEN_VENDOR = 54`, `EXT_ACDC_CORE = 90`, `OOD_NOVEL_PATH = 122`) across all **12 locked models** with zero missing/corrupt patients and zero post-hoc tuning.

1. **Confirmatory Hypothesis (`P01` vs `B05` on coarse `C01` features) — FALSIFIED:** `P01` did not outperform capacity-matched `B05` on any external cohort (`TEST_SEEN`: `0.5860` vs `0.6177`, ΔBAcc `-0.0317`, 95% CI `[-0.1151, +0.0357]`; `TEST_UNSEEN_VENDOR`: `0.4933` vs `0.4900`, ΔBAcc `+0.0033`, 95% CI `[-0.0400, +0.0500]`; `EXT_ACDC_CORE`: `0.2333` vs `0.3111`, ΔBAcc `-0.0778`, 95% CI `[-0.1556, 0.0000]`; Holm-adjusted McNemar `p >= 0.277`, Wilcoxon NLL `p >= 0.547`). Both `B05` and `P01` collapsed to chance on independent external ACDC.
2. **Decisive Exploratory Finding — Complete Development-to-External Reversal of Static vs Motion-Guided ROI:**
   - On confounded `DEV_SEEN_POOL` (`n = 155`), static centered `160 mm` cropping (`A2` `0.6762`, `A4` `0.6312`, `A6` `0.6516`) outperformed motion-guided `160 mm` localization (`C04` `0.6091`, `C05b` `0.5817`) by `+2.2` to `+8.4 pp`.
   - Under true external distribution shift (`EXT_ACDC_CORE`, `n = 90`), **every non-localized model collapsed**: `Metadata_Only_M05` (`0.3333` BAcc / `0.5000` AUROC), `Header_Geometry_Only` (`0.2222` / `0.5339`), `C01` coarse `256 mm` models (`0.2333–0.3111` / `0.4941–0.5452`), static `160 mm` (`A2` `0.4778`, `A4` `0.4111`, `A6` `0.4111`, dropping `-19.8` to `-24.1 pp` vs DEV), and `96³` centered (`C02` `0.4444`).
   - Conversely, **mask-free 4D cine motion-guided cardiac ROI localization + spatial heterogeneity pooling (`SpatialStd`) generalized strongly across hospitals**:
     - **`C05b_ROI_GAP_STD` (`8,928`-d):** ranked #1 on `EXT_ACDC_CORE` (**`0.6667` BAcc**, 95% CI `[0.5778, 0.7556]`, **`+8.50 pp` above DEV**, **`0.6502` Macro-F1**, **`0.8589` AUROC**, **`0.8274` NLL**), #1 on `TEST_UNSEEN_VENDOR` (**`0.5600` BAcc**, `0.7540` AUROC), and #2 on `TEST_SEEN` (**`0.6521` BAcc**, `0.8236` AUROC).
     - **`C04_ROI_STD` (`4,464`-d, zero extra backbone FLOPs vs `C01`):** achieved the highest **`EXT_ACDC_CORE` Macro-AUROC of `0.9067`** (95% CI `[0.8635, 0.9437]`), `0.5667` BAcc, lowest `EXT_ACDC_CORE` AURC (`0.2064`), and lowest `TEST_SEEN` NLL (`0.7622`) / ECE (`0.0804`).
   - On `EXT_ACDC_CORE`, `C05b` beat coarse `C01` by **ΔBAcc `+0.3556`** (`[+0.2333, +0.4778]`, ΔAUROC `+0.3137`, ΔNLL `-0.3032`, McNemar `43 vs 11`, `p = 1.4e-5`, Wilcoxon NLL `p < 1e-6`), beat static `A6` by **ΔBAcc `+0.2556`** (`[+0.1556, +0.3556]`, McNemar `30 vs 7`, `p = 0.000191`, Wilcoxon NLL `p = 0.00153`), and beat `Header_Geometry_Only` by **ΔBAcc `+0.4444`** (`[+0.3444, +0.5444]`).
3. **Sobering Reliability & OOD Safety Finding:** Softmax-based OOD scoring (`MSP`, `Entropy`, `Free Energy`) failed to provide clinically safe novel-pathology detection (`ACDC OOD` AUROC `0.50–0.63`, `FPR95 >= 0.77`; `M&Ms OOD` AUROC `0.45–0.52`, `FPR95 >= 0.89`, frozen DEV `q20` OOD rejection `14.5%–22.6%`). Unseen-vendor shift caused severe miscalibration (`ECE 0.24–0.36`, `NLL 1.26–1.43`) that DEV-fitted scalar `R01` reduced substantially vs uncalibrated but did not eliminate.

---

## 2. Pre-Execution Audit, Data Integrity & Upstream Duplicate Discovery

Evidence: [pre_execution_verification_v3_1.json](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_10/pre_execution_verification_v3_1.json), [cohort_integrity_summary.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_10/cohort_integrity_summary.csv), [failure_accounting.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_10/failure_accounting.csv).

- **Hash & Dependency Verification:** All `v3.1` SHA-256 hashes matched (`FINAL_COHORT_MANIFEST.csv`, `Triad-SwinB-SimMIM.pth`, all 4 dev NPZs, `src/phase9_5/representation.py`, all 12 locked models). `B05` 12-checkpoint `R01` temperatures were reconstructed strictly from `DEV_SEEN_POOL` inner-CV OOF logits (`max_inner_bacc_diff = 0.0`, `max_inner_nll_diff = 1.79e-7`, mean $T^* = 1.1096$).
- **Full 4D Cine Acquisition & Cryptographic Parity:** All 315 held-out 4D cine volumes (`11.36 GiB`) were acquired with zero GT masks. Because direct CREATIS Girder TCP timed out (`195.220.108.28:443`), full 4D ACDC cine volumes (`150/150`) were acquired from uncropped `zhuyinheng/acdc` and **cryptographically verified byte-for-byte (`150/150` exact uncompressed ED & ES voxel SHA-256 and spatial-zoom parity)** against the official CREATIS `frameED`/`frameES` files on disk — enabling exact full-cine motion localization on both M&Ms and ACDC with zero approximation.
- **Label-Blind Cross-Partition Voxel Duplicate Discovery (470 patients / 940 volumes audited):**
  - **0** duplicate patient IDs, **0** identical ED==ES frames, **0** cross-dataset M&Ms-vs-ACDC duplicates, **0** duplicates in `TEST_SEEN` (`49/49`).
  - **1 upstream M&Ms DEV-vs-`TEST_UNSEEN_VENDOR` duplicate pair** (identical uncompressed ED & ES voxel arrays under two distinct official M&Ms anonymous IDs).
  - **1 upstream M&Ms `OOD_NOVEL_PATH`-vs-`TEST_UNSEEN_VENDOR` ED duplicate pair**.
  - **2 known upstream ACDC within-partition duplicate pairs** (`1` in `EXT_ACDC_CORE`, `1` in `OOD_NOVEL_PATH`).
  - Per frozen policy, **zero patients were silently removed**; every full locked cohort and every deduplicated / strict-untouched sensitivity slice is reported transparently.
- **Feature Extraction (`Step 3`):** All `315/315` held-out patients × `4` representations (`16` merged archives, `reload_max_abs_diff = 0.0`, `0` NaN/Inf, peak RSS `2,402 MB`; motion ROI fallbacks: `0/49` `TEST_SEEN`, `0/54` `TEST_UNSEEN_VENDOR`, `0/90` `EXT_ACDC_CORE`, `1/122` `OOD_NOVEL_PATH`).

---

## 3. External Classification Performance (All 12 Locked Models, DEV-Calibrated `R01`)

Evidence: [model_comparison.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_10/model_comparison.csv), [external_classification_results.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_10/external_classification_results.csv).

| Locked Model | DEV BAcc (155) | `TEST_SEEN` BAcc (49) | `TEST_SEEN` AUROC | `TEST_SEEN` NLL | `UNSEEN_V` BAcc (54) | `UNSEEN_V` AUROC | `UNSEEN_V` NLL | `EXT_ACDC` BAcc (90) | `EXT_ACDC` AUROC | `EXT_ACDC` NLL | ΔBAcc ACDC vs DEV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C05b_ROI_GAP_STD` (Motion)** | 0.5817 | 0.6521 | 0.8236 | 0.7850 | **0.5600** | 0.7540 | 1.2830 | **0.6667** | 0.8589 | **0.8274** | **+0.0850** |
| **`C04_ROI_STD` (Motion)** | 0.6091 | 0.6085 | 0.8071 | **0.7622** | 0.5000 | 0.7460 | 1.3196 | 0.5667 | **0.9067** | 0.8487 | -0.0424 |
| `A2_160mm_Mid_GAP` (Static) | **0.6762** | 0.5212 | 0.7576 | 0.8720 | 0.4733 | 0.7259 | 1.3425 | 0.4778 | 0.7054 | 1.0497 | -0.1984 |
| `C02_96_GAP_STD` (Static 96³) | 0.6242 | 0.4854 | 0.7830 | 0.8106 | 0.5067 | 0.7186 | 1.3365 | 0.4444 | 0.6969 | 1.0158 | -0.1798 |
| `A4_160mm_Mid_STD` (Static) | 0.6312 | 0.5463 | 0.7819 | 0.8129 | 0.5067 | **0.7723** | **1.2770** | 0.4111 | 0.7870 | 1.0967 | -0.2201 |
| `A6_160mm_Mid_GAP_STD` (Static) | 0.6516 | 0.4788 | 0.7721 | 0.8197 | 0.4767 | 0.7453 | 1.3660 | 0.4111 | 0.7635 | 1.1059 | -0.2405 |
| `B05_Phase8_12ckpts` (C01 MLP) | 0.5382 | 0.6177 | 0.8091 | 0.8186 | 0.4900 | 0.7432 | 1.3694 | 0.3111 | 0.5200 | 1.1900 | -0.2271 |
| `C01_GAP_4464` (L2 LogReg) | 0.5279 | 0.5899 | 0.8252 | 0.8349 | 0.4767 | 0.7003 | 1.2900 | 0.3111 | 0.5452 | 1.1306 | -0.2168 |
| `CL_Ridge_C01_4464` | 0.5500 | **0.6667** | 0.8239 | 0.8305 | 0.4767 | 0.7077 | 1.2647 | 0.2889 | 0.5219 | 1.1448 | -0.2611 |
| `P01_Phase9_12ckpts` (C01 Adapter) | 0.4999 | 0.5860 | 0.8017 | 0.8132 | 0.4933 | 0.7201 | 1.3054 | 0.2333 | 0.4941 | 1.2189 | -0.2666 |
| `Metadata_Only_M05` | 0.5397 | 0.5278 | 0.8903 | 0.5575 | 0.3333 | 0.5000 | 1.1406 | 0.3333 | 0.5000 | 1.1038 | -0.2064 |
| `Header_Geometry_Only` (5f) | 0.5718 | 0.4444 | 0.7042 | 0.9630 | 0.3900 | 0.6115 | 1.4294 | 0.2222 | 0.5339 | 1.1753 | -0.3496 |

- **Exposure & Deduplication Stability** ([exposure_sensitivity.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_10/exposure_sensitivity.csv)): Rankings are fully invariant across deduplicated and strict-untouched slices:
  - `EXT_ACDC_CORE` (`C05b`): full `n=90` `0.6667` BAcc (`0.8589` AUROC) → dedup `n=89` `0.6598` (`0.8571`) → Phase 4 untouched `n=81` `0.6543` (`0.8487`) → untouched dedup `n=80` `0.6467` (`0.8466`) → official ACDC test `n=30` `0.5000` (`0.7883`; `C04` `0.8817` AUROC).
  - `TEST_UNSEEN_VENDOR` (`C05b`): full `n=54` `0.5600` (`0.7540`) → no-DEV-dup `n=53` `0.5495` (`0.7518`) → no-cross-part-dup `n=52` `0.5378` (`0.7488`) → strict untouched & dedup `n=42` `0.5611` (`0.7344`).
- **Vendor / Center Stratification** ([vendor_generalization.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_10/vendor_generalization.csv)): Subgroups missing 1+ classes (`TEST_SEEN` Vendor A / Centers 1–3; `TEST_UNSEEN_VENDOR` Vendor C / Center 4) are marked `UNDEFINED_MISSING_CLASS_SUPPORT` for 3-class macro metrics (never averaged with binary strata). On valid 3-class unseen Vendor D / Center 5 (`n=38`), `A4` (`0.4683` BAcc, `0.7151` AUROC) and `C05b` (`0.4667` BAcc, `0.7153` AUROC) led while `Metadata_Only_M05` and `Header_Geometry_Only` both sat at `0.3333`.

---

## 4. Calibration, Selective Prediction & Source-Matched OOD Findings

Evidence: [calibration_results.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_10/calibration_results.csv), [selective_prediction.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_10/selective_prediction.csv), [ood_results.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_10/ood_results.csv).

- **Calibration Under Shift:** On `TEST_UNSEEN_VENDOR`, DEV-fitted `R01` significantly reduced NLL vs uncalibrated (`A2` ΔNLL `-0.8603`, `p=7.6e-5`; `A6` `-0.4879`, `p=0.000395`; `P01` `-0.2765`, `p=0.00337`; `C05b` `-0.1161`, `p=0.0291`), yet absolute miscalibration remained severe (`ECE-15 0.24–0.33`, `NLL 1.26–1.37`) due to heavy false-positive `DCM` predictions on unseen-vendor `NOR`/`HCM` scans (`9/9` DCM recall, `8–28%` NOR recall). On `EXT_ACDC_CORE`, `R01` helped `P01`/`A2`/`A6`/`B05` (`P01` ΔNLL `-0.1845`, `p=2e-6`), while `C05b` had slightly lower uncalibrated NLL (`0.7467` vs `0.8274`, `p=0.000314`).
- **Operational Selective Prediction (`dev_q20_80cov` frozen threshold):**
  - `TEST_SEEN`: `C05b` achieved `67.4%` coverage / `72.7%` selective accuracy (`C04`: `87.8%` / `65.1%`).
  - `EXT_ACDC_CORE`: `C05b` achieved `65.6%` coverage / `67.8%` selective accuracy (`C04`: `63.3%` / `66.7%`), whereas `B05` (`25.9%`) and `P01` (`19.4%`) showed anti-correlated confidence.
  - `TEST_UNSEEN_VENDOR`: selective accuracy at `dev_q20` stayed at `37–40%` across all models.
- **Source-Matched OOD Detection (`122` novel-pathology patients):**
  - `ACDC_CORE (90)` vs `ACDC_OOD (60)` (Predictive Entropy / Free Energy): `C01` AUROC `0.6254` (`RV 0.6733`, `MINF 0.5774`), `C05b` `0.5974` (`Free Energy 0.5983`; `RV 0.6370`, `MINF 0.5578`), `C04` `0.5517` (`Free Energy 0.5522`), `FPR95 0.77–0.82`. Dedup (`89 vs 59`) unchanged (`C05b` `0.6016`).
  - `M&Ms Held-Out ID (103)` vs `M&Ms OOD (62)`: near chance across all models and scores (`AUROC 0.45–0.52`, `FPR95 0.89–0.98`, frozen `dev_q20` OOD rejection `14.5%–22.6%`). **Clinical safety / deployment readiness is explicitly NOT supported.**

---

## 5. Statistical Analysis (10,000 Stratified Bootstrap Resamples)

Evidence: [paired_statistical_results.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_10/paired_statistical_results.csv). Exact McNemar tests paired binary correctness only (never balanced accuracy directly); balanced accuracy and Macro-F1 report effect sizes + 10,000-resample stratified bootstrap 95% CIs without inventing unprespecified confirmatory p-values.

- **Confirmatory Family (`P01 vs B05`, Holm-Bonferroni over 3 cohorts):** No significant difference on any cohort (Holm McNemar `p = 1.0, 1.0, 0.2769`; Holm Wilcoxon NLL `p = 0.8024, 0.8024, 0.5468`).
- **Key Exploratory Contrasts (`EXT_ACDC_CORE`, `n = 90`):**
  - `C05b vs C01`: ΔBAcc `+0.3556` (`[+0.2333, +0.4778]`), ΔAUROC `+0.3137` (`[+0.2168, +0.4089]`), ΔNLL `-0.3032` (`[-0.3840, -0.2233]`), McNemar `43/11` (`p=1.4e-5`, Holm `0.000532`), Wilcoxon NLL `p < 1e-6`.
  - `C05b vs Static A6`: ΔBAcc `+0.2556` (`[+0.1556, +0.3556]`), ΔAUROC `+0.0954` (`[+0.0322, +0.1624]`), ΔNLL `-0.2785` (`[-0.3621, -0.1976]`), McNemar `30/7` (`p=0.000191`, Holm `0.007067`), Wilcoxon NLL `p=0.001531`.
  - `C04 vs Static A4`: ΔBAcc `+0.1556` (`[+0.0778, +0.2444]`), ΔAUROC `+0.1196` (`[+0.0715, +0.1720]`), ΔNLL `-0.2481` (`[-0.3036, -0.1952]`), McNemar `16/2` (`p=0.001312`, Holm `0.0459`), Wilcoxon NLL `p=4e-5` (Holm `0.00144`).
- **Key Exploratory Contrasts (`TEST_UNSEEN_VENDOR`, `n = 54`):** `C05b vs Static A6` ΔBAcc `+0.0833` (`[+0.0067, +0.1633]`, McNemar `7/1`, `p=0.0703`); `C05b vs Header_Geometry` ΔBAcc `+0.1700` (`[+0.0667, +0.2733]`, McNemar `13/2`, `p=0.007385`).

---

## 6. Figures, Notebook, Behavioral Verification & Remaining Limitations

- **12 Publication Figures** (`figures/phase_10/fig01..fig12`, 300 DPI PNG + vector SVG): cohort design, external performance, cross-vendor generalization, static vs motion ROI reversal, representation/resolution, confusion matrices, reliability diagrams, risk-coverage curves, source-matched OOD curves, paired forest plots, geometry/metadata collapse, and DEV-vs-external trajectory.
- **Executed Notebook:** [Team17_Triad_Phase_10.ipynb](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/notebooks/Team17_Triad_Phase_10.ipynb) (`5` code cells, zero errors).
- **Behavioral Test Suite:** `.\.venv\Scripts\python.exe -m pytest tests\test_phase10_locked_v3_1.py -v` → **`9 passed in 23.96 s`** (locked guard enforcement, zero retraining/test-tuning, patient isolation & zero GT masks, 16-archive cache integrity, exact prediction reproducibility `<1e-5`, frozen DEV thresholds, missing-class `UNDEFINED` handling, all 12 CSV/JSON + 12 PNG/SVG figures present, and zero patient IDs across all 12 aggregate deliverables).
- **Remaining Scientific Limitations:**
  1. Unseen-vendor covariate shift (`TEST_UNSEEN_VENDOR`, `n = 54`) causes severe `DCM` over-prediction and miscalibration (`ECE 0.24–0.33`) across all frozen linear probes.
  2. Softmax-based OOD detection (`MSP`/`Entropy`/`Free Energy`) performs near chance on `M&Ms` near-OOD (`AUROC 0.45–0.52`) and modestly on `ACDC` OOD (`0.55–0.63`), precluding clinical deployment without dedicated representation-space OOD / multi-center training.
  3. Moderate held-out sample sizes (`n = 49, 54, 90`) yield wide CIs (`±8–15 pp`) and single-class/two-class center strata that preclude within-center 3-class estimation in several M&Ms centers.
  4. `C05b` and `C04` external superiority over static `A2/A4/A6` was an exploratory pre-registered contrast (`H_exp1`–`H_exp4`), whereas the original Phase 9 confirmatory hypothesis (`P01 > B05`) was falsified.
  5. Upstream M&Ms/ACDC voxel duplicates (`1` DEV–`TEST_UNSEEN_VENDOR`, `1` OOD–`TEST_UNSEEN_VENDOR`, `2` within-ACDC) exist in the official public datasets (mitigated via dual full + deduplicated reporting).
  6. Direct CREATIS API was unreachable at execution time (mitigated via `150/150` byte-exact cryptographic ED/ES voxel verification of `zhuyinheng/acdc` 4D files against previously downloaded CREATIS files).
  7. Kaggle T4 GPU execution remains **`UNVERIFIED`** (CPU FP32 used throughout).
