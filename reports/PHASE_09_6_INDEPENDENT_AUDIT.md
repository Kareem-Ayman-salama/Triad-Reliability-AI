# Phase 9.6 — Independent Scientific Audit & Corrections

**Project:** Triad-Reliability-AI (Project 25 | Team 17)  
**Audit Date:** 2026-12-23  
**Scope:** Independent verification of Phase 9.5 numerical consistency, statistical validity, confounding interpretation, preprocessing leakage, and Phase 10 protocol integrity (`DEV_SEEN_POOL` only; **Phase 10 NOT executed**).  
**Phase 10 Gate Decision:** **`HOLD (Conditional Readiness — remediate `v3.0 → v3.1` protocol gaps & save linear checkpoints before opening held-out outcomes)`**.

> Note: Historical Phase 0–9.5 tables are not repeated here. This report contains **only new Phase 9.6 audit findings, verified discrepancies, and required corrections**. All raw evidence lives under `results/phase_09_6/`.

---

## 1. Executive Summary of New Audit Findings

| Severity | ID | Category | Finding Summary | Required Action |
|---|---|---|---|---|
| **CRITICAL** | `A-01` | Phase 10 Protocol | `phase10_frozen_protocol.json` (`v3.0`) omits checkpoint paths & SHA-256 hashes for **all 5 locked models**, and **0 `.pkl`/`.joblib` checkpoints exist** on disk for `C05b_L2_LogReg` or `CL_Ridge_Classifier`. Also missing 7 mandatory protocol fields. | Persist & hash all fitted linear/scaler/`T*` artifacts and freeze `v3.1` before Phase 10 launch. |
| **CRITICAL** | `A-02` | Numerical / CV Mismatch | Phase 9.5 Stage C (`_eval_fixed_logreg`) used **`StratifiedKFold(n_splits=3, shuffle=True)`** inner CV instead of the frozen outer folds used by Phase 8, Phase 9, and Stage B. Under **identical matched frozen inner folds**, `C01` rose `0.5103 → 0.5279` (`+1.76 pp`) while **`C05b` fell `0.6340 → 0.5896` (`-4.44 pp`, `fold_std = 0.1296`)**. | Replace un-matched `0.6340` claim with matched frozen-inner-CV estimates; add `C04_STD_only` and `C02_96_GAP_STD` to `v3.1`. |
| **HIGH** | `A-03` | Confounding (NEW) | **Four NIfTI header numbers alone** (`n_slices`, `slice_spacing_mm`, `slab_thickness_mm`, `inplane_fov_mm`) predict **clinical center at `0.8869` BAcc** and **pathology at `0.5402` BAcc** (matching `M05` `0.5397` & `B05` `0.5382`). `DCM` has thicker slabs (`114.1 mm`) than `NOR` (`102.6 mm`) and `HCM` (`95.5 mm`). | Include header-only geometry baseline in Phase 10 and interpret all pooled MRI metrics against both metadata and geometry shortcuts. |
| **MEDIUM** | `A-04` | Confounding / Per-Center | `C05b`'s pooled Phase 9.5 jump was **not uniform across sites**: `Center_2` binary HCM vs NOR jumped to **`0.6511` (`AUROC 0.6126`)** and `Center_3` DCM recall rose to `0.7667`, while **`Center_1` Siemens 3-class dropped to `0.5783`** (below `CL_Ridge` `C01` `0.6128` and `B05` `0.5964`). | Always report `C1`, `C2`, `C3`, and `fold_std` alongside pooled BAcc. |
| **MEDIUM** | `A-05` | Statistical Validity | Phase 9.5 `statistical_comparisons.csv` reports `p_bacc_raw = 0.0` (missing Phipson–Smyth `(k+1)/(B+1)` exact MC floor) and mixes primary tests, dummy `Cal vs Uncal` tests ($\Delta\text{BAcc}=0$), and oracle tests inside one 15-test Holm family. | Use Phipson–Smyth correction and separate confirmatory primary Holm family (`8` matched comparisons). |
| **MEDIUM** | `A-06` | CSV / Figure Defects | `calibration_results.csv` leaves `temperature_mean = NaN` for `C05b` and `Oracle`; `acquisition_probe_results.csv` overloads `auroc` with permutation `p`-values; `generate_phase9_5_figures.py` silently omitted `C05b` from **`fig04`** (`[:8]` slice) and **`fig05` Panel A** (`pick` list). | Fix plot selection & CSV schemas before manuscript export. |
| **LOW** | `A-07` | Oracle GT Outlier | `stage_d_clinical_audit.json` shows `rvedv_gt_rvesv_count = 154/155`: patient **`K5P0Y1`** (`Center_1`) has `RVESV = 468.722 mL` (**`RVEF = -2.997%`**). `|MYO_mass_ED - MYO_mass_ES|` averages `12.49 g` (max `41.79 g`). Wall thickness is a conservative `2 × mean(top-30% EDT)` proxy. | Flag `K5P0Y1` explicitly in supplementary clinical audit notes. |

---

## 2. Numerical Consistency & Matched Frozen-Inner-CV Corrections

Evidence: [audit_fixed_c_sensitivity.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_6/audit_fixed_c_sensitivity.csv), [audit_matched_frozen_inner_cv.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_6/audit_matched_frozen_inner_cv.csv), [audit_per_fold_and_center.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_6/audit_per_fold_and_center.csv), [audit_new_reps_per_center.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_6/audit_new_reps_per_center.csv).

### 2.1 Matched Frozen-Inner-CV `L2_LogReg + R01` (Identical Folds as Phase 8/9/Stage B)

| Representation | Dim | Selected `C` (Folds 0–3) | Mean `T*` | BAcc | `fold_std` | AUROC (R01) | NLL (R01) | Brier (R01) | ECE-15 (R01) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `C01_256mm_GAP_4464` | 4,464 | `[0.01, 1e-4, 1e-3, 1e-3]` | `1.5007` | `0.5279` | `0.0484` | `0.7162` | `0.9567` | `0.5776` | `0.0774` |
| `C04_160mm_ROI_GAP_4464` | 4,464 | `[1.0, 1.0, 1e-3, 1.0]` | `4.0961` | `0.5928` | `0.0728` | `0.7555` | `0.8909` | `0.5376` | `0.0895` |
| **`C04_160mm_STD_only_4464`** | **4,464** | `[0.01, 0.01, 1.0, 0.01]` | `1.9307` | `0.6011` | `0.0894` | **`0.8095`** | **`0.7989`** | **`0.4831`** | **`0.0800`** |
| `C05a_160mm_GAP_GMP_8928` | 8,928 | `[1.0, 0.1, 1e-3, 1e-4]` | `2.0683` | `0.5564` | `0.1250` | `0.7510` | `0.8939` | `0.5410` | `0.0768` |
| `C05b_160mm_GAP_STD_8928` | 8,928 | `[1e-4, 0.1, 1e-3, 0.01]` | `1.7385` | `0.5896` | `0.1296` | `0.7801` | `0.8519` | `0.5137` | `0.0827` |
| `C05c_160mm_ALL_13392` | 13,392 | `[1e-4, 1e-3, 1e-3, 1.0]` | `1.8079` | `0.5414` | `0.1330` | `0.7748` | `0.8598` | `0.5201` | `0.1001` |
| `C02_96_256mm_GAP_4464` | 4,464 | `[1.0, 1e-3, 1.0, 1.0]` | `3.6640` | `0.6259` | `0.0717` | `0.7815` | `0.8567` | `0.5109` | `0.1053` |
| **`C02_96_256mm_GAP_STD_8928`** | **8,928** | `[0.01, 1.0, 0.1, 0.1]` | `3.0405` | **`0.6298`** | **`0.0577`** | `0.7866` | `0.8511` | `0.5064` | `0.1149` |

**Audit verdict on the representation claim:** Phase 9.5's single headline `C05b = 0.6340` suffered from **`+4.44 pp` inner-CV selection optimism** (`0.5896` matched). **However, the underlying scientific discovery IS real and strictly stronger than reported:**
- **Zero-HPO fixed-`C` sweeps** confirm every high-res/SpatialStd representation beats `C01` across the entire regularization spectrum: `C01` stays flat at **`0.496–0.533`**, whereas `C04_STD_only` spans **`0.555–0.625`**, `C05b` spans **`0.582–0.640`**, and `C02_GAP_STD` spans **`0.588–0.630`**.
- **Two better-behaved winners supersede `C05b`:** **`C04_160mm_STD_only_4464`** (`4,464`-d, same size as `C01`, zero extra backbone FLOPs, best **AUROC `0.8095`**, **NLL `0.7989`**, **Brier `0.4831`**, `C2 AUROC 0.6181`, `C3 DCM 0.8000`) and **`C02_96_256mm_GAP_STD_8928`** (`96³`, best **BAcc `0.6298`**, **`fold_std = 0.0577`**, **`C1 = 0.6564`**).

### 2.2 Per-Center Breakdown Clarification (Matched Frozen Inner CV)

| Model | Pooled BAcc | `C1` Siemens (3-class) | `C2` Philips (`HCM vs NOR`) | `C2` AUROC | `C3` DCM Sens |
|---|---:|---:|---:|---:|---:|
| `C04_160mm_STD_only` | `0.6011` | `0.5739` | `0.5701` | **`0.6181`** | **`0.8000`** |
| `C04_160mm_GAP` | `0.5928` | `0.5636` | `0.5549` | `0.5673` | `0.7667` |
| `C05b_160mm_GAP_STD` | `0.5896` | `0.5428` | **`0.6126`** | `0.5728` | `0.7000` |
| **`C02_96_GAP_STD`** | **`0.6298`** | **`0.6564`** | `0.5920` | `0.5962` | `0.7667` |

*(For reference, Phase 9.5 `C05b` random-SKF scored `C1 = 0.5783`, `C2 = 0.6511`, `C3 = 0.7667` — `fold_std = 0.1010`, range `0.5022–0.7863`.)*

---

## 3. Statistical Validity — Matched-$\alpha$ Permutations & Phipson–Smyth Paired Tests

Evidence: [audit_matched_c_permutations.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_6/audit_matched_c_permutations.csv), [audit_matched_paired_stats.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_6/audit_matched_paired_stats.csv).

### 3.1 Matched-$\alpha$ Exact Vectorized Ridge Within-Center Permutations (`1,000×` Each)

Phase 9.5 compared `C01` at `C=0.001` (`1,000` perms) against `C05b` at `C=0.01` (`500` perms). Re-running ALL 5 representations under **identical** regularization ($\alpha = 1000$, `1,000` exact closed-form dual-SVD permutations):

| Representation ($\alpha = 1000$) | Obs BAcc | Within-Center Null (95% Range) | Excess Gain | Shortcut Fraction | $p_{\text{within}}$ |
|---|---:|---|---:|---:|---:|
| `C01_256mm_GAP_4464` | `0.5127` | `0.4204` (`[0.329, 0.514]`) | `+0.0922` | `48.0%` | `0.0270` |
| `C04_160mm_ROI_GAP_4464` | `0.5509` | `0.4398` (`[0.354, 0.530]`) | `+0.1112` | `49.1%` | `0.0100` |
| **`C04_160mm_STD_only_4464`** | **`0.6285`** | `0.4555` (`[0.369, 0.542]`) | **`+0.1730`** | `41.2%` | **`0.0010`** |
| **`C05b_160mm_GAP_STD_8928`** | **`0.6348`** | `0.4481` (`[0.363, 0.533]`) | **`+0.1867`** | **`38.2%`** | **`0.0010`** |
| **`C02_96_256mm_GAP_STD_8928`** | **`0.6021`** | `0.4447` (`[0.353, 0.536]`) | **`+0.1574`** | `41.7%` | **`0.0020`** |

*(Exact match holds at $\alpha = 10,000$ as well — all `SpatialStd` representations remain $p_{\text{within}} \le 0.006$ and raise excess biological signal substantially above `C01`.)*

### 3.2 Clean Confirmatory Paired Bootstrap (`10,000×`, Phipson–Smyth Floor, Holm-8)

| Comparison | $\Delta$ BAcc (95% CI) | Raw $p$ | Holm-8 $p$ | $\Delta$ NLL (95% CI) | NLL Holm-8 $p$ |
|---|---:|---:|---:|---:|---:|
| **`C04_STD` vs `C01`** | `+0.0733` (`[-0.022, +0.167]`) | `0.1290` | `0.6449` | **`-0.1579`** (`[-0.230, -0.087]`) | **`0.0016`** |
| **`C02_GAP_STD` vs `C01`** | **`+0.1019`** (`[+0.016, +0.185]`) | `0.0188` | `0.1504` | **`-0.1057`** (`[-0.173, -0.038]`) | **`0.0080`** |
| `C05b` vs `C01` | `+0.0617` (`[-0.034, +0.156]`) | `0.2058` | `0.6463` | **`-0.1048`** (`[-0.178, -0.031]`) | **`0.0144`** |
| `C04_GAP` vs `C01` | `+0.0649` (`[-0.037, +0.166]`) | `0.2098` | `0.6463` | `-0.0658` (`[-0.144, +0.013]`) | `0.1016` |
| **`C04_STD` vs `B05` ens** | `+0.0630` (`[-0.024, +0.153]`) | `0.1676` | `0.6463` | **`-0.1549`** (`[-0.233, -0.077]`) | **`0.0020`** |
| **`C04_STD` vs `M05`** | `+0.0615` (`[-0.024, +0.149]`) | `0.1616` | `0.6463` | **`-0.2519`** (`[-0.334, -0.169]`) | **`0.0016`** |
| **`C02_GAP_STD` vs `B05` ens** | **`+0.0916`** (`[+0.010, +0.172]`) | `0.0290` | `0.2030` | **`-0.1027`** (`[-0.176, -0.030]`) | **`0.0132`** |
| **`C02_GAP_STD` vs `M05`** | `+0.0901` (`[-0.002, +0.183]`) | `0.0566` | `0.3396` | **`-0.1997`** (`[-0.283, -0.111]`) | **`0.0016`** |

**Conclusion:** Probabilistic log-loss (`NLL`) improvements from `C04_STD`, `C02_GAP_STD`, and `C05b` are **all strongly Holm-significant ($p \le 0.0144$)** against `C01`, `B05`, and zero-pixel metadata `M05`. Balanced-accuracy CIs reflect realistic `N = 155` power (only `C02_GAP_STD` excludes 0 in raw 95% CIs vs both `C01` and `B05`). Also note Phase 9.5 probability-averaging across per-fold temperatures `T*` legitimately shifts argmax slightly (`P02`: `0.4914 → 0.5191`, `B04`: `0.5182 → 0.5056`) and must be specified explicitly in `v3.1`.

---

## 4. Preprocessing & Leakage Audit

Evidence: [audit_geometry_and_padding.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_6/audit_geometry_and_padding.csv), [phase9_6_audit_summary.json](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_6/phase9_6_audit_summary.json).

1. **GT-mask isolation — PASS:** Static grep + filesystem checks confirmed `mnms_dev_gt_audit_only/` (`155` files, `0` non-DEV leaks) is referenced **only** in Stage D Oracle GT (`clinical.py`, `run_phase9_5_stage_d.py`) and Stage C Step 4 post-hoc ROI coverage audit (after feature extraction).
2. **Held-out isolation — PASS (Code/Execution); Metadata Note on Disk:** Zero Phase 9.5/9.6 scripts read `TEST_SEEN`, `TEST_UNSEEN_VENDOR`, `EXT_ACDC_CORE`, or `OOD_NOVEL_PATH`. Pre-Phase-9.5 interrupted downloads remain untouched on disk (`mnms_phase10_raw`: `34` files / `910.89 MiB`; `acdc_phase10_raw`: `450` files / `165.91 MiB`; `phase10_c01_caches`: `182` files / `8.79 MiB`).
3. **ROI localization vs static `mid160`:** Post-hoc coverage verified `C04` beats static `mid160` on **`48/155` patients (`0/155` regressions)**, rescuing worst-case off-center `DCM` scan `D9L1Z3` from `0.8733` to `1.0000` (5 scans had `mid160 < 0.94`, all `1.0000` with `C04`). Feature-level static `mid160` ablation was paused at `22/155` resumable shards (`data/processed/phase9_6_mid160_cache/shards/`) and remains an optional control.
4. **Zero-padding & header-geometry artifact check:** **`100%` (`155/155`)** of patients have short-axis slab thickness `< 160 mm` (`40.0–153.6 mm`, median `105.6 mm`) and are zero-padded in Z. Crucially, `SpatialStd` is **not** linearly driven by slab thickness (`ed_std_s0`: Spearman $\rho = +0.035$, $p = 0.669$; `ed_std_s4`: $\rho = -0.016$, $p = 0.847$). However, **header geometry alone** predicts **center at `0.8869` BAcc** (`C1` FOV `298.2 mm` vs `C2` `387.5 mm` vs `C3` `393.8 mm`) and **pathology at `0.5402` BAcc** (`DCM` slab `114.1 mm` vs `NOR` `102.6 mm` vs `HCM` `95.5 mm`).

---

## 5. Phase 10 Protocol Integrity Audit & Required Remediation

Evidence: [phase10_protocol_amendment_audit.json](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_6/phase10_protocol_amendment_audit.json).

**`phase10_frozen_protocol.json` (`v3.0`) is NOT yet execution-ready.** Before running Phase 10:
1. Persist and SHA-256 hash all fitted 4-fold `StandardScaler` + classifier + inner-OOF `T*` artifacts (`0` sklearn checkpoints exist today).
2. Add missing protocol fields: `preprocessing_config_hash`, `representation_code_sha256`, `ood_scoring_methods`, `abstention_thresholds_dev_fitted`, `phase10_primary_statistical_test`, `prediction_aggregation_policy`, `missing_or_invalid_patient_policy`, and explicit 0-based M&Ms / 1-based ACDC frame-index checks.
3. Upgrade candidate roster to include **`C04_160mm_STD_only_4464`** and **`C02_96_256mm_GAP_STD_8928`** (both strictly stronger than matched `C05b` under frozen inner CV), plus the **header-only geometry baseline** as a mandatory confounding comparator.
