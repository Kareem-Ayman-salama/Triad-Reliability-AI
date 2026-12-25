# Frozen Experimental Protocol (Pre-Registration Before Phase 6–8 Execution)

**Protocol Freeze Status:** **PROPOSED FREEZE — SUBJECT TO MASK-FREE RAW DATA INGESTION & KAGGLE T4 SMOKE GATE**  
**Date:** 2026-12-06  
**Primary Cohort Manifest Reference:** [COHORT_ACCOUNTING.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/COHORT_ACCOUNTING.csv)

---

## 1. Authoritative Patient-Level Cohorts and Zero-Leakage Splits

To resolve all three integrity issues found during Phase 0–4 review (14-patient small `val` size, `B0L3Y2` Phase 4 sample leakage, and `C8J7L5/E3F5U2/C8O0P2` missing-metadata recovery), the frozen protocol locks **five mutually exclusive patient partitions** (`0` shared PIDs across any two partitions):

| Partition ID | Cohort Source | Vendors & Centers | Exact `N` & Class Breakdown | Allowed Protocol Usage |
|---|---|---|---|---|
| **`DEV_SEEN_POOL`** | M&Ms Official `train` (`141`) + Official `val` Seen-Vendors (`14`) | **Siemens (`A`, C1)** & **Philips (`B`, C2/C3)** | **`N = 155`** (`DCM: 60, HCM: 53, NOR: 42`) — partitioned into **5 patient-stratified CV folds** (`~124 train / 31 val` per fold) | Model training (`train` folds), early stopping & hyperparameter tuning (`val` fold), validation-only `T`-scaling (`R01`), covariance/centroid estimation (`R02`, train folds only). Never evaluated as final test. |
| **`TEST_SEEN` (`E01`)** | M&Ms Official `test` Seen-Vendors ONLY | **Siemens (`A`, C1: 12)** & **Philips (`B`, C2/C3: 37)** | **`N = 49`** (`DCM: 28, HCM: 9, NOR: 12`) | **Locked Internal Test (`E01`).** Evaluated **once** per frozen configuration after CV ensemble/model selection. Zero Phase 4 exposure. |
| **`TEST_UNSEEN_VENDOR` (`E02`)** | M&Ms Official `val` + `test` Unseen-Vendors (`GE` & `Canon`) | **GE (`C`, C4: 16)** & **Canon (`D`, C5: 38)** | **`N = 54`** (`DCM: 9, HCM: 20, NOR: 25`) *(incl. recovered `C8J7L5 HCM, E3F5U2 NOR` from UB `211230` CSV; also report sensitivity excluding Phase-4-exposed `B0L3Y2` -> `N=53` and excluding `C8J7L5/E3F5U2` -> `N=52`)* | **Locked Held-Out Vendor/Center Shift Test (`E02`).** Never used in `T`-fitting, threshold selection, or model selection. |
| **`EXT_ACDC_CORE` (`E03`)** | CREATIS ACDC (`training` + `testing` official `Info.cfg`) | **Siemens 1.5T Aera / 3T Trio** (Dijon, France) | **`N = 90`** (`NOR: 30, DCM: 30, HCM: 30`) | **Locked Independent External Hospital Cohort (`E03`).** *(Note prior Triad 2026 registration-eval disclosure & 13 `train` Phase 4 sample check; report sensitivity check on untouched `testing` subset `N=30` core separately.)* |
| **`OOD_NOVEL_PATH` (`R01`/`R02`)** | M&Ms Near-OOD (`62`) + ACDC Novel Pathologies (`60`) | M&Ms Centers 1–5 (`62`) + ACDC Dijon (`60`) | **`N = 122`** (`ACDC: 30 MINF, 30 RV`; `M&Ms: 25 Other, 15 ARV, 15 HHD, 4 IHD, 2 LVNC, 1 AHS`) | **Locked Open-Set / Novel-Pathology Abstention Evaluation.** Combined with ID tests (`TEST_SEEN`, `TEST_UNSEEN_VENDOR`, `EXT_ACDC_CORE`) strictly at test time to measure OOD `AUROC` & selective `AURC`. Never seen during training or `T`-fitting. |

*(Excluded permanently from labeled modeling: `25` M&Ms `Training/Unlabeled` with `ED=0, ES=0` and `30` M&Ms restricted challenge subjects absent from OpenDataset.)*

### Leakage Prevention Rules (Enforced Automated CI Guards)
1. **Patient-ID Disjointness Assertion:** `assert set(DEV_SEEN_POOL) & set(TEST_SEEN | TEST_UNSEEN_VENDOR | EXT_ACDC_CORE | OOD_NOVEL_PATH) == set()`.
2. **Preprocessing Isolation:** Normalization (`q_low`, `q_high` per scan) and mask-free FOV geometry (no `*_gt.nii.gz` file reads permitted anywhere in the inference/preprocessing codebase!) guarantee zero spatial label leakage and zero cross-patient leakage.
3. **Training-Fold-Only Fit Statistics:** `StandardScaler` (linear baselines), inverse-class weights, adapter parameters, and optional Ledoit-Wolf `(mu_k, Sigma)` centroids (`R02`) are fitted **strictly within each CV training fold (`~124` pts, or `10%/25%/50%` sub-draws)**.
4. **Validation-Only Calibration & Thresholding:** Scalar temperature `T` (`R01`) and selective combination weight `beta` (`R02`) are fitted strictly on **seen-vendor out-of-fold CV validation predictions (`N=155` pooled OOF or fold-matched `31`)**, NEVER on `TEST_SEEN`, `TEST_UNSEEN_VENDOR`, `EXT_ACDC_CORE`, or `OOD_NOVEL_PATH`.

---

## 2. Candidate Models and Baselines (`B01–B05`, `P01`, `R01–R02`)

| Model ID | Backbone / Input Features | Adaptation / Classifier Head | Trainable Params (Approx.) | Scientific Isolation Purpose |
|---|---|---|---:|---|
| **`B01`** | Frozen `Triad-SwinB-SimMIM` **ED-only** last stage (`768-d`) | `LayerNorm + Linear(768, 3)` | `3,843` | Triad paper Sec. 2.2.2 baseline using single diastole phase |
| **`B02`** | Frozen `Triad-SwinB-SimMIM` **ES-only** last stage (`768-d`) | `LayerNorm + Linear(768, 3)` | `3,843` | Single systole phase baseline |
| **`B03`** | Frozen `Triad-SwinB-SimMIM` **`[ED, ES]` concat** last stage (`1,536-d`) | `LayerNorm + Linear(1536, 3)` | `7,683` | Tests temporal pairing without multi-scale features |
| **`B04`** | Frozen `Triad-SwinB-SimMIM` **multi-scale `[ED, ES, ES-ED]` (`4,464-d`)** *(+ `[ED, ES]` `2976-d` ablation)* | Stage `LayerNorm` + `Linear(4464, 3)` | `16,371` | Isolates hierarchical multi-scale value vs `B03` cleanly before adding adapter nonlinearity |
| **`B05`** | Identical `4,464-d` multi-scale `[ED, ES, ES-ED]` input | **Parameter-matched Standard 2-Layer MLP** (`4464 -> 83 -> 83 -> 3` w/ LN & Dropout) | `~378k` | Matches `P01` parameter capacity within `< 2%` to test whether stage-gating & residual structure add value over generic MLP |
| **`P01`** | Identical `4,464-d` multi-scale `[ED, ES, ES-ED]` input | **Proposed Lightweight Phase-Aware Residual Adapter** (`Stage-LN + Factored 64-d Stage Gates + Residual Bottleneck r=128 + Linear Head`) | **`~373k`** (`2.0%` of Swin-B) | Proposed PEFT representation module (`+ H_spec` spectral norm tested as ablation in `E05`) |
| **`R01`** | Any base model (`B04`, `B05`, `P01`) | **Validation-Only Temperature Scaling** (`T > 0` minimizing NLL on CV val logits) + MSP/Entropy abstention | `1` scalar (`T`) | Clean, zero-hyperparameter calibration & standard selective prediction baseline |
| **`R02`** | `P01` (+ `R01` `T`-scaled logits) | **Optional Hybrid Logit + Shrunk Mahalanobis Distance Abstention** | `<= 1` scalar (`beta`) | Promoted ONLY if `E05` proves statistically/practically superior AURC & OOD AUROC over `R01` alone |
| **`J01`** *(Journal Optional)* | **Domain-Specific `CineMA` Reference** (Frozen probe / published FT checkpoint on identical splits) | Reference comparator (`89.5M` SAX `ConvViT`, `74.9k` UKB CMR pretrained) | — | Domain-matched upper-bound context (NOT equal-pretraining PEFT baseline) |

---

## 3. Feature Caching & Multi-Seed Execution Protocol

1. **Feature Extraction Pass (`extract_features.py`):** Run once on Kaggle T4 (or local CPU for verification) using `TriadHead.eval()` (`torch.no_grad()`) across all `408+` patients (`DEV_SEEN_POOL 155 + TEST_SEEN 49 + TEST_UNSEEN_VENDOR 54 + EXT_ACDC_CORE 90 + OOD_NOVEL_PATH 122`). Cache float32 stage tensors `e_{0..4}` keyed by immutable preprocessing config hash (`SHA-256`).
2. **Cross-Validation & Seeds (`E01–E04`):** Every learned model (`B01–B05`, `P01`) trains across **5 patient-stratified folds** within `DEV_SEEN_POOL` × **3 fixed random seeds** (`42, 101, 2026` -> `15` trained fold checkpoints/model). For `TEST_SEEN`, `TEST_UNSEEN_VENDOR`, and `EXT_ACDC_CORE`, evaluate per-seed ensemble mean probabilities (average calibrated probabilities across the 5 CV folds per seed, then report mean ± std across the 3 seeds and pooled 95% bootstrap CIs!).
3. **Limited-Label Regimes (`E04`):** Within each of the 5 CV training folds (`~124` patients), draw stratified nested sub-samples of **`10%` (~12 pts), `25%` (~31 pts), `50%` (~62 pts), and `100%` (~124 pts)** (ensuring `>= 3` samples per class even at `10%`), repeated across 3 sampling seeds. Evaluate the same locked `TEST_SEEN`, `TEST_UNSEEN_VENDOR`, and `EXT_ACDC_CORE` test sets.

---

## 4. Standardized Metrics & Patient-Level Statistical Protocol (`E07`)

- **Primary Discrimination Metrics (Patient-Level):**
  1. **Balanced Accuracy (`BAcc`)** — primary metric (robust to `M&Ms` `DCM/HCM/NOR` class imbalance)
  2. **Macro-AUROC** (OvR), **Macro-F1**, and **Matthews Correlation Coefficient (`MCC`)**
- **Primary Reliability Metrics (Patient-Level):**
  3. **Expected Calibration Error (`ECE`, 15 equal-mass or adaptive bins)**, **Brier Score**, and **Negative Log-Likelihood (`NLL`)**
  4. **Selective Prediction:** **AURC** and **E-AURC** (Excess AURC above oracle risk ordering), plus **Balanced Accuracy @ `70%` and `80%` Coverage** (following *Aperstein et al., Sci. Rep. 2026*)
  5. **Open-Set Novel-Pathology OOD Rejection (`OOD_NOVEL_PATH`):** **OOD Detection AUROC**, **AUPR**, and **FPR@95%TPR** separating unseen conditions (`MINF, RV, HHD, ARV, Other, IHD, LVNC, AHS`) from known ID classes (`NOR, DCM, HCM`)
- **Statistical Inference (`E07`):**
  - Compute **10,000-resample paired stratified patient-level bootstrap 95% confidence intervals** for all primary endpoints across `TEST_SEEN` (`N=49`), `TEST_UNSEEN_VENDOR` (`N=54`), and `EXT_ACDC_CORE` (`N=90`).
  - Run **two-sided paired permutation / bootstrap difference tests (`BAcc`, `ECE`, `AURC`)** and **McNemar's exact test** (binary correctness) comparing `P01` vs `B03`, `B04`, `B05`, and `P01+R01` vs `P01` / `R02` vs `R01`, adjusting p-values via **Holm–Bonferroni** across pre-specified hypotheses (`RQ1–RQ3`).
