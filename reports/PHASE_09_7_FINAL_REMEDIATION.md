# Phase 9.7 — Final Remediation and Protocol Freeze

**Project:** Triad-Reliability-AI (Project 25 | Team 17)  
**Date:** 2026-12-23  
**Scope:** Development-only remediation (`DEV_SEEN_POOL`, `n = 155`) resolving Phase 9.6 Independent Audit findings (`HOLD`). **Phase 10 was NOT executed.**  
**Status:** **`PASS` | `READY FOR LOCKED PHASE 10`** (guarded by `--execute-locked-phase10`)

> **AI-Assistance Disclosure:** Implementation, verification scripts, figures, notebook orchestration, and report drafting in Phase 9.7 were performed with authorized AI coding assistance under researcher oversight. All quantitative results trace directly to executable code and saved artifacts on disk.

---

## 1. Executive Summary & Acceptance Decision

Phase 9.7 resolves all Phase 9.6 blockers (`A-01`–`A-07`, `mid160` ROI ablation completion, historical held-out exposure verification, geometry/padding sensitivity, statistical validity separation, model serialization with reload parity, frozen Phase 10 protocol `v3.1`, and guarded dry run) strictly on `DEV_SEEN_POOL` (`n = 155`) without accessing held-out voxels, feature arrays, labels, or predictions.

- **Decisive New Finding:** Completing the matched 8-way preprocessing ablation (`155/155` patients) revealed that **`160 mm` FOV / `2.5 mm` physical resolution** — *not* motion-guided ROI localization — drives the gain over coarse `C01` (`256 mm` FOV, `4.0 mm`). `A2_160mm_Mid_GAP_4464` achieved **BAcc `0.6762`** (`+14.84 pp` vs `A1_256mm_Mid_GAP_4464`, 95% CI `[+6.37, +23.43]`, exact McNemar `36 vs 12`, `p = 0.000717`, ΔNLL `-0.0967`, Wilcoxon `p = 0.000297`). Motion-guided ROI localization degraded BAcc relative to static geometric-midpoint `160 mm` cropping across all three pooling modes (`-2.22 pp` to `-8.42 pp`).
- **Residual Limitations Preserved Honestly:** NIfTI header geometry alone achieves `0.9940` Vendor, `0.8869` Center, and `0.5402` Pathology BAcc (`slab_thickness_mm` alone = `0.5585`). `inplane_fov_mm` correlates strongly with `SpatialStd` (`ed_std_s0_mean`: Spearman ρ = `+0.6650`, `p < 1e-20`; `ed_std_s4_mean`: ρ = `+0.2820`, `p = 0.000379`). Unmasked vs masked pooling exhibits `27.93%` mean relative L2 shift for `STD` (cosine `0.9611`).
- **Original Confirmatory Hypothesis Unchanged:** `P01 > B05` on `C01` remains falsified and locked as a negative control. All Phase 9.5–9.7 contrasts are explicitly exploratory.
- **Final Decision:** **`READY FOR LOCKED PHASE 10`** (awaiting explicit researcher invocation of `--execute-locked-phase10`).

---

## 2. Task 1 — Historical Held-Out Exposure Audit (Metadata Only)

Evidence: [historical_exposure_audit.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_7/historical_exposure_audit.csv). No held-out voxels, feature arrays, labels, or predictions were opened.

| Partition | Expected | Phase 4/5 Smoke | Pixel-Untouched | Strict No-Header-Untouched | Pre-P9.5 Disk State | Extraction | Inference / Metrics / Outcomes |
|---|---:|---:|---:|---:|---|---|---|
| `DEV_SEEN_POOL` | 155 | 14 | 141 | 141 | 155/155 complete raw + GT audit | YES (DEV only) | YES (Phases 8–9.7 DEV CV) |
| `TEST_SEEN` | 49 | 0 | 49 | 49 | Partial raw download (2026-12-17): `1` `.gz` + `11` `.tmp` | NO | **NO / NO / NO** |
| `TEST_UNSEEN_VENDOR` | 54 | 10 | 44 | 42 | `0` files on disk | NO | **NO / NO / NO** |
| `EXT_ACDC_CORE` | 90 | 9 | 81 | 81 | Complete raw (2026-12-16): `180` `.nii.gz` | Pre-P9.5 C01 only (`2026-12-17T07:22Z`, `90` pts / `180` vols) | **NO / NO / NO** |
| `OOD_NOVEL_PATH` | 122 | 4 | 118 | 117 | ACDC complete (`120` `.gz`); M&Ms partial (`19` `.gz` + `3` `.tmp`) | NO | **NO / NO / NO** |

**Key corrections & facts:**
- Fixed a `v3.0` protocol typo that misattributed a `TEST_UNSEEN_VENDOR` Phase 4/5 smoke case to `TEST_SEEN`. All `49/49` `TEST_SEEN` patients are marked `UNTOUCHED` in `FINAL_COHORT_MANIFEST.csv`.
- `results/phase_10/` contains **only** a single pre-Phase-9.5 extraction-timing CSV (`ext_acdc_extract_partial.csv`, `572` B, `2026-12-17T09:22:38+02:00`: `90` valid patients, `180` volumes, `reload_max_abs_diff = 0.0`, `nan_or_inf_count = 0`, `encoder_frozen_ok = True`, `1` within-partition ED/ES duplicate group). It contains zero patient IDs, zero labels, zero predictions, and zero evaluation metrics.
- `figures/phase_10/` does not exist. Because historical smoke-subset exposure and pre-P9.5 `EXT_ACDC_CORE` C01 extraction occurred, Phase 10 `v3.1` reports **both full cohorts and strict untouched sensitivity slices**.

---

## 3. Task 2 — Completed `mid160` Extraction & Matched 8-Way ROI Ablation

`mid160` extraction resumed from `22` verified shards and completed all `155/155` `DEV_SEEN_POOL` patients (`newly_extracted = 133`, `resumed = 22`, `815.98 s`, `24,357,266` B, SHA-256 `b56f0f62b9f0a46705aee78359523f140061ddbd04694c093daf1b54261cc586`, `encoder_frozen_ok = true`; metadata: [mid160_extraction_meta.json](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_6/mid160_extraction_meta.json)).

### 3.1 Matched 8-Way Ablation (`L2_LogReg` + Frozen Inner CV + Inner-OOF `R01` TS)

Evidence: [matched_8way_roi_ablation.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_7/matched_8way_roi_ablation.csv).

| Model ID | Dim | Mean $T^*$ | BAcc (Cal) | Fold SD | Macro-F1 | AUROC (Cal) | NLL (Cal) | Brier | ECE-15 | AURC | C1 3-Class BAcc | C2 Bin BAcc | C3 DCM Sens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1_256mm_Mid_GAP_4464` | 4464 | 1.5004 | 0.5279 | 0.0484 | 0.5288 | 0.7161 | 0.9568 | 0.5776 | 0.0774 | 0.3963 | 0.5503 | 0.4821 | 0.6333 |
| **`A2_160mm_Mid_GAP_4464`** | 4464 | 3.1864 | **0.6762** | 0.0505 | **0.6753** | 0.7875 | 0.8601 | 0.4995 | 0.1587 | 0.2941 | **0.7039** | **0.6250** | **0.8667** |
| `A3_160mm_MotionROI_GAP_4464` | 4464 | 4.0535 | 0.5920 | 0.0841 | 0.5908 | 0.7553 | 0.8913 | 0.5383 | 0.1119 | 0.3268 | 0.5636 | 0.5371 | 0.8000 |
| `A4_160mm_Mid_STD_4464` | 4464 | 1.8396 | 0.6312 | 0.0922 | 0.6312 | 0.8182 | **0.7753** | 0.4621 | 0.0894 | **0.2327** | 0.6683 | 0.5893 | 0.7667 |
| `A5_160mm_MotionROI_STD_4464` | 4464 | 2.0656 | 0.6091 | 0.0800 | 0.6090 | 0.8114 | 0.7967 | 0.4819 | 0.0867 | 0.2483 | 0.5739 | 0.5893 | 0.8000 |
| **`A6_160mm_Mid_GAP_STD_8928`** | 8928 | 2.2981 | 0.6516 | 0.0624 | 0.6504 | **0.8207** | 0.7828 | **0.4592** | 0.0779 | 0.2536 | 0.6794 | 0.6044 | 0.8000 |
| `A7_160mm_MotionROI_GAP_STD_8928` | 8928 | 2.2127 | 0.5817 | 0.1172 | 0.5810 | 0.7795 | 0.8520 | 0.5141 | **0.0760** | 0.2812 | 0.5428 | 0.6126 | 0.7000 |
| `A8_96_256mm_Mid_GAP_STD_8928` | 8928 | 3.0184 | 0.6242 | 0.0609 | 0.6246 | 0.7871 | 0.8495 | 0.5066 | 0.0910 | 0.2831 | 0.6453 | 0.5920 | 0.7667 |

### 3.2 Factorial Paired Contrasts (Bootstrap 95% CIs vs Exact Null Tests)

Evidence: [factorial_roi_effects.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_7/factorial_roi_effects.csv).

| Contrast | ΔBAcc | BAcc 95% CI | McNemar (a/b) | Exact McNemar $p$ | ΔNLL | NLL 95% CI | Wilcoxon NLL $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FOV_effect_GAP: A2_Mid160 vs A1_Mid256` | **+0.1484** | [+0.0637, +0.2343] | 36 / 12 | **0.000717** | **-0.0967** | [-0.1709, -0.0196] | **0.000297** |
| `Motion_effect_GAP: A3_Motion vs A2_Mid160` | -0.0842 | [-0.1778, +0.0098] | 18 / 32 | 0.064909 | +0.0312 | [-0.0567, +0.1197] | 0.352906 |
| `Motion_effect_STD: A5_Motion vs A4_Mid160` | -0.0222 | [-0.0977, +0.0499] | 14 / 17 | 0.720100 | +0.0214 | [-0.0414, +0.0836] | 0.300129 |
| `Motion_effect_GAP_STD: A7_Motion vs A6_Mid160` | -0.0700 | [-0.1531, +0.0124] | 14 / 26 | 0.080690 | +0.0692 | [-0.0028, +0.1412] | **0.026744** |
| `STD_effect_Mid160: A4_STD vs A2_GAP` | -0.0450 | [-0.1243, +0.0349] | 15 / 23 | 0.255875 | **-0.0848** | [-0.1551, -0.0121] | **0.002265** |
| `STD_effect_Motion160: A5_STD vs A3_GAP` | +0.0170 | [-0.0645, +0.0969] | 21 / 18 | 0.749259 | **-0.0946** | [-0.1476, -0.0424] | **0.000932** |
| `Dim_effect_Motion160: A7_GAP_STD vs A5_STD` | -0.0274 | [-0.0931, +0.0383] | 10 / 15 | 0.424356 | +0.0552 | [+0.0193, +0.0914] | **0.014244** |
| `Res_effect_96_vs_64: A8_96 vs A1_C01` | **+0.0963** | [+0.0108, +0.1801] | 29 / 14 | **0.031539** | **-0.1073** | [-0.1744, -0.0408] | **0.001385** |
| `Res_vs_MotionROI: A8_96 vs A5_Motion_STD` | +0.0151 | [-0.0627, +0.0918] | 19 / 17 | 0.867939 | +0.0527 | [-0.0186, +0.1250] | 0.085689 |

**Interpretation:** Physical resolution (`160 mm` FOV at `64³`, or `96³` at `256 mm`) produces large, statistically robust gains in both discrimination and probability calibration over `C01`. `SpatialStd` consistently improves proper scoring (`NLL` reduced by `-0.0848` to `-0.0946`, both `p < 0.0025`). Conversely, **motion-guided ROI localization hurts `DEV_SEEN_POOL` performance compared to simple centered `160 mm` cropping**, particularly inside `Center_1` (`A2` `0.7039` vs `A3` `0.5636`; `A6` `0.6794` vs `A7` `0.5428`). Both static (`A2/A4/A6`) and motion-ROI (`C04/C05b`) models are locked in Protocol `v3.1` to test generalization objectively on unseen scanners and external ACDC rather than cherry-picking on `DEV_SEEN_POOL`.

---

## 4. Task 3 — Geometry, Acquisition Shortcuts & Padding Sensitivity

Evidence: [geometry_and_padding_sensitivity.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_7/geometry_and_padding_sensitivity.csv), [padding_mask_sensitivity.json](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_7/padding_mask_sensitivity.json).

- **5 NIfTI header features only** (`n_slices`, `z_spacing`, `slab_mm`, `inplane_fov`, `pad_frac_160`): Vendor BAcc = **`0.9940`**, Clinical Center BAcc = **`0.8869`**, Pathology BAcc = **`0.5402`**, within `Center_1` (`n=71`) = **`0.5869`**, within `Center_2` (`n=54`, HCM vs NOR) = **`0.5646`**.
- **Single-feature shortcut:** `slab_thickness_mm` alone achieves **`0.5585`** pathology BAcc; `inplane_fov_mm` alone achieves `0.3592`.
- **Within `Center_1` comparison:** `Header_Geometry_Only` (`0.5869`) beats motion-ROI models (`A3` `0.5636`, `A5` `0.5739`, `A7` `0.5428`), whereas static `160 mm` models (`A2` `0.7039`, `A6` `0.6794`, `A4` `0.6683`) and `96³` (`A8` `0.6453`) beat header geometry substantially.
- **Residual FOV encoding inside `SpatialStd`:** `ed_std_s0_mean` vs `inplane_fov_mm` Spearman ρ = **`+0.6650`** (`p < 1e-20`); `ed_std_s4_mean` vs `inplane_fov_mm` Spearman ρ = **`+0.2820`** (`p = 0.000379`). Correlations with `pad_frac_160` were non-significant (`ρ = -0.0346, p = 0.669`; `ρ = +0.0156, p = 0.847`), which is **not** proof of independence.
- **Padding-mask sensitivity (`24` DEV patients):** Unmasked vs foreground-masked pooling yields `GAP` mean cosine = `0.89142` (min `0.83108`), `STD` mean cosine = `0.96110` (min `0.93906`), and `STD` mean relative L2 shift = **`27.93%`**.

---

## 5. Task 4 — Audit Corrections (`A-01`–`A-07`)

All historical Phase 9.5 files remain untouched; versioned replacements reside in `results/phase_09_7/`:

1. **Calibration temperature traceability (`A-01`):** [calibration_results_corrected_v2.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_7/calibration_results_corrected_v2.csv) adds explicit `temperature_policy` distinguishing `fixed_T_1.0`, `inner_oof_R01_verified`, and `inner_oof_R01_applied_scalar_not_serialized_in_p95` (`C05b`, `ORACLE_GT_Clin`) so no blank scalar is misread as uncalibrated.
2. **Overloaded AUROC column (`A-02`):** [acquisition_probes_corrected_v2.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_7/acquisition_probes_corrected_v2.csv) moves permutation-control $p$-values (`0.000999`, `0.032967`) out of `auroc` into `permutation_p_value` with `auroc_corrected = NaN` on permutation rows.
3. **Incomplete calibration figure (`A-03`):** [fig02_calibration_corrected_all_candidates.png](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/figures/phase_09_7/fig02_calibration_corrected_all_candidates.png) restores the omitted `C05b` curve alongside `C01`, `B05`, `P01`, `C04`, `C02`, and `M05`.
4. **Flagged RV outlier (`A-04`):** [rv_outlier_audit_anonymized.json](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_7/rv_outlier_audit_anonymized.json) audits `DEV_RV_OUTLIER_01` (anonymized, `Center_1`, `DCM`, `LVEDV=413.611 mL`, `LVEF=13.165%`, `RVEDV=455.083 mL`, `RVESV=468.722 mL`, `RVEF=-2.997%`, `12` nonzero RV slices in both ED and ES). Classified as valid severe RV dilation / basal segmentation variability and **preserved** in the cohort.
5. **Reconciled `C01`, `C05b`, and `P03` series (`A-05`–`A-07`):** [reconciled_c01_p03_metrics.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_7/reconciled_c01_p03_metrics.csv) reconciles `C01` Stage B frozen-inner (`0.5279`) vs Stage C random-SKF (`0.5103`), `C05b` Stage C random-SKF (`0.6340`, vs P9.6 matched frozen-inner `0.5896` and P9.7 `A7` `0.5817`), and `P03` 3-seed ensemble (`0.5632` cal) vs `Ctrl_MLP_P03` (`0.5698` cal / `0.5715` uncal).

---

## 6. Task 5 — Statistical & Scientific Validity Assessment

- **Separated inference roles:** 10,000-resample stratified patient-level percentile bootstrap 95% CIs are strictly separated from finite-sample exact null hypothesis tests (exact two-sided McNemar on paired correctness for BAcc/accuracy; Wilcoxon signed-rank on paired patient NLL).
- **Phipson–Smyth correction:** Applying a Monte Carlo floor `(k+1)/(B+1)` does *not* by itself validate bootstrap hypothesis testing.
- **Descriptive permutation excess (P9.6 matched-α, `α=1000`, `1,000×`):** Retained from [audit_matched_c_permutations.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_6/audit_matched_c_permutations.csv) as **descriptive permutation excess** (not causal biological proof): `C01` `+0.09224` (`p=0.02697`), `C04_GAP` `+0.11116` (`p=0.00999`), `C04_STD` `+0.17297` (`p=0.001`), `C05b` `+0.18671` (`p=0.001`), `C02_96_GAP_STD` `+0.15744` (`p=0.002`).
- **Pre-specified vs exploratory:** Original Phase 9 confirmatory hypothesis (`P01 > B05` on `C01`) stays locked as falsified. Every Phase 9.5–9.7 contrast is labeled **exploratory**; Phase 10 `v3.1` applies Holm–Bonferroni strictly within its pre-locked confirmatory family.

---

## 7. Tasks 6, 7 & 8 — Serialization, Frozen Protocol `v3.1`, and Guarded Dry Run

- **Serialized Models (`12` locked entries):** [serialized_models_manifest.json](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_7/serialized_models_manifest.json) tracks `10` 4-fold `.joblib` bundles under `checkpoints/phase_09_7/` (`C01_GAP`, `CL_Ridge_C01`, `C04_ROI_STD`, `C05b_ROI_GAP_STD`, `C02_96_GAP_STD`, `A2_160mm_Mid_GAP`, `A4_160mm_Mid_STD`, `A6_160mm_Mid_GAP_STD`, `Header_Geometry_Only`, `Metadata_Only_M05` with `OneHotEncoder(handle_unknown='ignore')`) plus SHA-256 links to existing `B05` (`12` `.pt`) and `P01` (`12` `.pt`). Every bundle passed deterministic reload parity (**`reload_max_abs_diff = 0.0`** on all `10` `.joblib` bundles).
- **Protocol `v3.1`:** Original `results/phase_09_5/phase10_frozen_protocol.json` (`v3.0`) preserved unchanged. New [phase10_frozen_protocol_v3_1.json](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_7/phase10_frozen_protocol_v3_1.json) locks all required fields, DEV-only MSP abstention quantiles (`q10`, `q20`, `q30`), source-separated OOD cohorts (`OOD_MNMS_NEAR_OOD` vs `OOD_ACDC_MINF_RV`), 0-based vs 1-based frame indexing rules, and `execution_guard_flag: "--execute-locked-phase10"`.
- **Guarded Dry Run (`PASS`):** `scripts/run_phase10_locked_v3_1.py` refuses execution without `--execute-locked-phase10`. `--dry-run` on `3` DEV patients + `5` synthetic OOD fixtures completed in `32.48 s` ([phase10_dry_run_report.json](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_7/phase10_dry_run_report.json)): `held_out_accessed: false`, `encoder_frozen_ok: true`, `all_probs_finite_and_unit_sum: true`, `frame_indexing_0based_1based_pass: true`, `atomic_write_verified: true`.

---

## 8. Figures, Notebook & Verification

- **Figures (`figures/phase_09_7/`, 300 DPI PNG + SVG):** `fig01_matched_8way_roi_ablation`, `fig02_calibration_corrected_all_candidates`, `fig03_geometry_and_matched_perm_excess`.
- **Executed Notebook:** [Team17_Triad_Phase_09_7.ipynb](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/notebooks/Team17_Triad_Phase_09_7.ipynb) (`5` code cells executed cleanly after scrubbing `historical_exposure_audit.csv`).
- **Tests:** `python -m pytest tests/test_phase9_7_remediation.py -v` → **`9 passed in 24.14 s`** (after scrubbing `historical_exposure_audit.csv` and tightening `test_p97_06` to verify `results/phase_10/` contains only the pre-P9.5 timing CSV `ext_acdc_extract_partial.csv`). Prior regression tests (`29/29` Phase 7–9.5 tests) all passed in the full Phase 9.7 suite run (`38/38` total passing across the two executions).

---

## 9. Remaining Limitations

1. Severe site-label and acquisition-geometry confounding remains present in `DEV_SEEN_POOL` (header-only BAcc `0.5402`; `inplane_fov_mm` vs `ed_std_s0_mean` ρ = `+0.6650`).
2. `DEV_SEEN_POOL` (`n = 155`) is small, causing wide confidence intervals (~`±8–9 pp` BAcc) and sensitivity to inner-CV regularization selection (`C05b` random-SKF `0.6340` vs frozen-inner `0.5896` / `A7` `0.5817`).
3. Unmasked vs masked pooling exhibits `27.93%` mean relative L2 shift for `STD`.
4. Pre-Phase-9.5 `EXT_ACDC_CORE` C01 extraction (`2026-12-17T07:22Z`) and Phase 4/5 smoke-subset exposure (`10` `TEST_UNSEEN_VENDOR`, `9` `EXT_ACDC_CORE`, `4` `OOD_NOVEL_PATH`) cannot be undone and require dual reporting (full + strict untouched subsets) in Phase 10.
5. Kaggle T4 GPU execution remains **`UNVERIFIED`** (CPU FP32 primary route).
6. Static vs motion-ROI findings reflect `DEV_SEEN_POOL` only and require confirmatory testing under unseen vendors and external ACDC in locked Phase 10.

---

## 10. Exact Next Action

Await explicit researcher authorization to execute locked Phase 10 using:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase10_locked_v3_1.py --execute-locked-phase10
```

Do **not** modify `phase10_frozen_protocol_v3_1.json` or tune thresholds/models after accessing held-out outcomes.
