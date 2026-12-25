# Phase 08 — Baseline Classification Experiments

## 1. Newly Implemented Modules (Authorized AI-Assisted Development)

Following the researcher's authorization of AI-assisted development (`2026-12-15`) and using only the verified Phase 7 `DEV_SEEN_POOL` feature archive ([../data/processed/phase7_c01_dev_cache/dev_seen_pool_c01_features.npz](../data/processed/phase7_c01_dev_cache/dev_seen_pool_c01_features.npz), SHA-256 `700a9ce6f83986da06d87ab749133fefea9fddc2cdce8690c321a4adaf48468b`), the following modular Phase 8 pipeline was implemented and tested:

- Configuration: [../configs/phase8_baselines.yaml](../configs/phase8_baselines.yaml)
- Baselines (`B01–B05`): [../src/models/baselines.py](../src/models/baselines.py)
- Frozen patient-level nested CV & integrity guard: [../src/training/cross_validation.py](../src/training/cross_validation.py)
- Deterministic CPU `FP32` trainer, checkpointing & sanity checks: [../src/training/trainer.py](../src/training/trainer.py)
- Patient-level metrics, calibration, stratified bootstrap CIs & McNemar tests: [../src/evaluation/metrics.py](../src/evaluation/metrics.py)
- Publication-quality figure generator (`PNG 300 DPI` + `SVG`): [../src/evaluation/plotting.py](../src/evaluation/plotting.py)
- Resumable experiment runner: [../scripts/run_phase8_baselines.py](../scripts/run_phase8_baselines.py)
- Behavioral & artifact verification suites: [../tests/test_phase8_baselines.py](../tests/test_phase8_baselines.py) and [../tests/test_phase8_artifacts.py](../tests/test_phase8_artifacts.py)

## 2. Executed Experimental Configurations

- **Cohort & Frozen Splits:** `DEV_SEEN_POOL` (`N = 155`: `DCM = 60`, `HCM = 53`, `NOR = 42`), using frozen 4-fold `cv_fold_4_dev` from [../FINAL_COHORT_MANIFEST.csv](../FINAL_COHORT_MANIFEST.csv) (SHA-256 `6651b514efbd2a2383c90b56fd10a10a85623f8ee31b4930a59ef297c558b9bc`): Fold `0` = `39`, Fold `1` = `39`, Fold `2` = `39`, Fold `3` = `38` patients (superseding earlier 5-fold draft wording). Held-out cohorts (`TEST_SEEN`, `TEST_UNSEEN_VENDOR`, `EXT_ACDC_CORE`, `OOD_NOVEL_PATH`) remained locked (`0` accesses).
- **Compute Environment:** CPU `FP32` (`torch==2.15.0+cpu`, `scikit-learn==1.9.1`, `scipy==1.18.1`, `matplotlib==3.11.2`). Kaggle Tesla T4 GPU remains **`UNVERIFIED`**.
- **Primary Metric (Pre-Registered in [../FROZEN_EXPERIMENTAL_PROTOCOL.md](../FROZEN_EXPERIMENTAL_PROTOCOL.md)):** Patient-level **Balanced Accuracy (`BAcc`)**, co-reported with **Macro-F1**, **Accuracy**, **Macro-AUROC (OvR)**, **Macro-AUPRC**, **MCC**, **NLL**, **Brier score**, and **ECE (15 bins)**.
- **Nested Inner-CV & Hyperparameter Tuning:** Within every outer fold's training set (`~116–117` patients), 3-fold inner CV over the remaining 3 frozen folds tuned `lr in {0.001, 0.0003}` × `weight_decay in {0.01, 0.1}` (`AdamW`, inverse-frequency class weights, `batch_size = 32`, early stopping `patience = 20` on inner-val NLL, min refit `10` epochs), selecting `(lr*, wd*)` by mean inner-val `BAcc` (tie-breaker: lowest inner-val `NLL`). Feature `StandardScaler` statistics and class weights were fitted strictly on each training split.
- **Baselines Executed (Mathematically Distinct):**
  - `B01`: ED last stage (`768-d`) `LayerNorm + Linear` (`3,843` params).
  - `B02`: ES last stage (`768-d`) `LayerNorm + Linear` (`3,843` params).
  - `B03`: `[ED, ES]` last stage (`1,536-d`) `LayerNorm + Linear` (`7,683` params).
  - `B04`: Multi-scale 5-stage (`[48, 96, 192, 384, 768]`) shared-across-phase `LayerNorm_s(C_s)` -> `[LN(ED), LN(ES), LN(ES)-LN(ED)]` (`4,464-d`) -> `Linear(4464, 3)` (`16,371` params).
  - `B05`: Conventional 2-hidden-layer GELU MLP on `paired_4464` (`4464 -> 80 -> 80 -> 3`, `Dropout=0.3`, `373,011` trainable params — within **`0.0628%`** of planned `P01`'s `372,777` params).

## 3. Actual Completed Run Counts

- **Primary Nested-CV Runs:** **`60 / 60`** (`5` models × `4` outer folds × `3` fixed seeds `[42, 101, 2026]`).
- **Inner-CV Tuning Runs:** **`720 / 720`** (`12` inner runs per outer fold × `60` primary runs).
- **Out-of-Fold (OOF) Patient Predictions:** **`2,325`** rows (`155` unique patients × `5` models × `3` seeds, `0` duplicates, `0` training-set leakage) saved in [../results/phase_08/oof_predictions.csv](../results/phase_08/oof_predictions.csv).
- **Reference & Sanity Runs:** `M00_MAJORITY` (`4` outer folds) + `SANITY_PERM_B04` (`4` outer folds with permuted training-fold labels, seed `42`).

## 4. Baseline Performance Comparison (`DEV_SEEN_POOL`, `N = 155`)

Values below are mean ± std across the `3` seeds ([../results/phase_08/baseline_summary.csv](../results/phase_08/baseline_summary.csv)), alongside the 3-seed probability ensemble `[95% stratified bootstrap CI]` ([../results/phase_08/statistical_summary.csv](../results/phase_08/statistical_summary.csv)):

| Model | Params | BAcc (Mean ± Std) | BAcc 3-Seed Ens [95% CI] | Macro-F1 (Mean ± Std) | Macro-AUROC (Mean ± Std) | Macro-AUPRC | NLL (Mean) | Brier (Mean) | ECE (Mean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M00_MAJORITY` | 0 | `0.3333` | `—` | `0.1860` | `0.4837` | `0.3253` | `1.0888` | `0.6603` | `0.0000` |
| `SANITY_PERM_B04` | 16,371 | `0.3670` | `—` | `0.3659` | `0.5379` | `0.3742` | `2.9352` | `1.0543` | `0.4998` |
| `B01` (ED Last) | 3,843 | `0.4253 ± 0.0318` | `0.4376` `[0.3631, 0.5155]` | `0.4261 ± 0.0325` | `0.6382 ± 0.0083` | `0.4642` | `1.0698` | `0.6522` | `0.1467` |
| `B02` (ES Last) | 3,843 | `0.4397 ± 0.0197` | `0.4298` `[0.3545, 0.5085]` | `0.4416 ± 0.0197` | `0.6531 ± 0.0077` | `0.4734` | `1.0585` | `0.6435` | `0.1566` |
| `B03` (`[ED,ES]` Last) | 7,683 | `0.4410 ± 0.0066` | `0.4575` `[0.3799, 0.5364]` | `0.4441 ± 0.0072` | `0.6570 ± 0.0108` | `0.4765` | `1.0764` | `0.6530` | `0.1674` |
| `B04` (Multi-Scale Linear) | 16,371 | `0.4914 ± 0.0326` | `0.5182` `[0.4409, 0.5973]` | `0.4955 ± 0.0313` | `0.6955 ± 0.0054` | `0.5140` | `1.1379` | `0.6625` | `0.2073` |
| `B05` (Param-Matched MLP) | 373,011 | **`0.5260 ± 0.0029`** | **`0.5382` `[0.4592, 0.6151]`** | **`0.5273 ± 0.0044`** | **`0.7166 ± 0.0051`** | **`0.5357`** | **`0.9780`** | **`0.5892`** | **`0.1327`** |

Per-seed breakdown (`BAcc` across seeds `42 / 101 / 2026` in [../results/phase_08/baseline_results.csv](../results/phase_08/baseline_results.csv)): `B01` = `0.4141 / 0.4006 / 0.4611`; `B02` = `0.4559 / 0.4455 / 0.4178`; `B03` = `0.4378 / 0.4367 / 0.4487`; `B04` = `0.5213 / 0.4961 / 0.4567`; `B05` = `0.5248 / 0.5240 / 0.5293`.

## 5. Per-Class Results (`NOR: 42`, `DCM: 60`, `HCM: 53`)

From [../results/phase_08/per_class_metrics.csv](../results/phase_08/per_class_metrics.csv) (mean across 3 seeds):

| Model | NOR (Prec / Sens / Spec / F1 / AUC) | DCM (Prec / Sens / Spec / F1 / AUC) | HCM (Prec / Sens / Spec / F1 / AUC) |
|---|---|---|---|
| `B01` | `0.285 / 0.365 / 0.658 / 0.320 / 0.550` | `0.603 / 0.533 / 0.779 / 0.566 / 0.754` | `0.412 / 0.377 / 0.725 / 0.393 / 0.611` |
| `B02` | `0.306 / 0.389 / 0.673 / 0.343 / 0.568` | `0.621 / 0.528 / 0.796 / 0.571 / 0.767` | `0.421 / 0.403 / 0.712 / 0.412 / 0.624` |
| `B03` | `0.274 / 0.381 / 0.625 / 0.319 / 0.554` | `0.604 / 0.533 / 0.779 / 0.566 / 0.765` | `0.496 / 0.409 / 0.784 / 0.448 / 0.652` |
| `B04` | `0.303 / 0.397 / 0.661 / 0.344 / 0.590` | `0.692 / 0.606 / 0.828 / 0.645 / 0.813` | `0.527 / 0.472 / 0.781 / 0.498 / 0.684` |
| `B05` | **`0.351 / 0.468 / 0.678 / 0.401 / 0.632`** | **`0.717 / 0.644 / 0.839 / 0.678 / 0.807`** | **`0.548 / 0.465 / 0.801 / 0.503 / 0.710`** |

## 6. Statistical Summary (`10,000` Stratified Patient Bootstrap Resamples)

From [../results/phase_08/statistical_summary.csv](../results/phase_08/statistical_summary.csv) on matched 3-seed ensemble OOF probabilities (`N = 155`):
- `B03 - B01`: `Delta-BAcc = +0.0199` (`[-0.0377, +0.0777]`, `p = 0.4908`, McNemar `p = 0.8238`)
- `B03 - B02`: `Delta-BAcc = +0.0277` (`[-0.0322, +0.0874]`, `p = 0.3654`, McNemar `p = 0.5034`)
- `B04 - B01`: `Delta-BAcc = +0.0806` (`[+0.0127, +0.1512]`, `p = 0.0182`, McNemar `p = 0.0428`), `Delta-Macro-AUROC = +0.0494` (`p = 0.0114`)
- `B04 - B03`: `Delta-BAcc = +0.0607` (`[-0.0081, +0.1323]`, `p = 0.0892`, McNemar `p = 0.0987`), `Delta-Macro-AUROC = +0.0355` (`[+0.0016, +0.0696]`, `p = 0.0388`)
- `B05 - B04`: `Delta-BAcc = +0.0200` (`[-0.0314, +0.0731]`, `p = 0.4446`, McNemar `p = 0.6291`), `Delta-Macro-AUROC = +0.0221` (`p = 0.0836`)

## 7. Computational Efficiency & Generated Figures

From [../results/phase_08/training_efficiency.csv](../results/phase_08/training_efficiency.csv) (total Phase 8 execution wall time **`2485.29 s` / `41.42 min`**, including `720` inner-CV fits, `60` outer refits, bootstrap CIs, sanity checks, and `16` figure exports):
- `B01`: `3,843` params, `322.19 s` total (`26.85 s/fold`), `0.0134 ms/patient` inference
- `B02`: `3,843` params, `358.64 s` total (`29.89 s/fold`), `0.0207 ms/patient` inference
- `B03`: `7,683` params, `327.75 s` total (`27.31 s/fold`), `0.0500 ms/patient` inference
- `B04`: `16,371` params, `393.02 s` total (`32.75 s/fold`), `0.1032 ms/patient` inference
- `B05`: `373,011` params, `508.89 s` total (`42.41 s/fold`), `0.0941 ms/patient` inference

All `8` figures (`PNG 300 DPI` + `SVG`) generated under `figures/phase_08/`: `fig01_baseline_macro_f1`, `fig02_baseline_balanced_accuracy`, `fig03_per_class_performance`, `fig04_confusion_matrices`, `fig05_multiclass_roc_curves`, `fig06_precision_recall_curves`, `fig07_training_efficiency`, and `fig08_trainable_parameters`.

## 8. Verification & Test Results

- **Automated Verification (`7 / 7 PASSED`):** `.\.venv\Scripts\python.exe -m pytest -v tests/test_phase8_baselines.py tests/test_phase8_artifacts.py` passed **`7 passed in 109.75s (0:01:49)`** (`0` failed, `0` skipped), verifying immutable SHA-256 hashes, strict train-only scaling/weights, zero fold overlap, `sklearn` metric parity, checkpoint reload bit-exactness, smoke pipeline, and exact reconstruction of `baseline_results.csv` from `oof_predictions.csv`.
- **Sanity Checks:** Majority baseline (`BAcc = 0.3333`) and permuted-label sanity check (`BAcc = 0.3670`, `Macro-AUROC = 0.5379`) confirm absence of leakage.

## 9. Scientific Interpretation

1. **Multi-Scale & Dual-Phase Representation Value:** Adding all 5 Swin stages and phase differences (`B04`: `0.4914` BAcc, `0.6955` AUROC) yields substantial discrimination gains over single-phase last-stage probing (`B01`: `0.4253`; `B02`: `0.4397`) and last-stage `[ED, ES]` (`B03`: `0.4410`).
2. **Calibration Instability Without Regularization or Scaling:** `B04`'s high-dimensional linear probe (`4,464-d`) suffers elevated miscalibration (`ECE = 0.2073`, `NLL = 1.1379`), whereas `B05` achieves the best baseline discrimination and calibration (`BAcc = 0.5260 ± 0.0029`, `Macro-AUROC = 0.7166 ± 0.0051`, `NLL = 0.9780`, `ECE = 0.1327`).
3. **Hardest Clinical Distinction (`NOR`):** Normal (`NOR`) remains consistently hardest across all baselines (`B05` F1 `0.401`, AUROC `0.632`), reflecting limited labeled training size (`N=42` `NOR` globally / `~31` per fold) and mask-free `256 mm` cropping preserving surrounding chest anatomy.

## 10. Remaining Limitations

- All Phase 8 metrics reflect seen-vendor CV (`DEV_SEEN_POOL`, `N = 155`); unseen-vendor (`TEST_UNSEEN_VENDOR`), external hospital (`EXT_ACDC_CORE`), and open-set (`OOD_NOVEL_PATH`) performance remain unmeasured by design until final test evaluation.
- Absolute accuracy (`0.5355`) and calibration (`ECE = 0.1327`) of frozen mask-free linear/MLP probes remain moderate; no temperature scaling (`R01`), phase gating (`P01`), or spectral regularization (`H_spec`) was applied yet.
- Kaggle T4 GPU compatibility remains `UNVERIFIED`.

## 11. Phase 8 Acceptance Decision

**`PASS`** — All `5` baselines (`60` primary + `720` inner-CV runs), sanity checks, `9` numerical artifacts, `16` figure files, and `7` behavioral/artifact tests passed cleanly with zero leakage and locked held-out partitions.

## 12. Recommended Phase 9 Starting Point

Proceed to **Phase 9** using the frozen `DEV_SEEN_POOL` feature cache and exact Phase 8 nested 4-fold protocol (`[42, 101, 2026]`):
1. Implement proposed **`P01` (Phase-Aware Multi-Scale Residual Adapter)** matched within `<= 1%` of `B05` (`373,011` params).
2. Evaluate **`R01` (Validation-Only Temperature Scaling)** strictly fit on OOF CV validation logits to resolve `B04`/`P01` miscalibration (`ECE`/`NLL`).
3. Evaluate limited-label scarcity (`10%, 25%, 50%, 100%`) and optional `H_spec`/`R02` hypotheses on `DEV_SEEN_POOL` before unlocking held-out cohorts.
