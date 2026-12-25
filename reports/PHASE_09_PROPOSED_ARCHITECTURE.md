# Phase 09 — Proposed Phase-Aware Adapter, Ablations, and Development Calibration

## 1. Final Architecture (`P01`) & Exact Parameter Counts

Following authorized AI-assisted development (`2026-12-15`), `P01` and controlled ablations (`A01–A03`) were locked in [../configs/phase9_proposed.yaml](../configs/phase9_proposed.yaml) (`config_sha256`: `d7019cbc7d4aaeb0fe9fa689f6ad9c5bd886be50b2f8c5ac4d585f3fe198f711`, protocol `v2.1_phase9_locked`) before outer-fold training:

- **`P01` ([../src/models/phase_aware_adapter.py](../src/models/phase_aware_adapter.py)) — `372,976` trainable params** (**`0.0094%`** difference from `B05`'s `373,011`):
  1. Shared-across-phase per-stage `LayerNorm_s(C_s)` across Triad stages `[48, 96, 192, 384, 768]`.
  2. Explicit phase-specific linear projections (`ED`, `ES`, `ES - ED`) mapping each stage into `d_s = 64`.
  3. Per-stage input-conditioned 3-way softmax phase gate `Linear(192, 3)` (zero-initialized -> uniform `1/3`, scaled by `3.0`).
  4. Input-conditioned 5-way softmax stage gate `Linear(320, 5)` (zero-initialized -> uniform `1/5`, scaled by `5.0`).
  5. Pre-LN residual bottleneck `320 -> 120 -> 320` (`GELU`, `Dropout = 0.25`, learnable scalar `gamma`, init `0.1`) + `Linear(320, 3)` (`NOR, DCM, HCM`).
- **Controlled Ablations ([../src/models/ablations.py](../src/models/ablations.py)):**
  - `A01` (No Adaptive Phase/Stage Gating — uniform fusion): **`368,476`** params (`-1.21%` vs `P01`).
  - `A02` (No Explicit `ES - ED` Branch — 2-way phase gate on `ED, ES`): **`275,819`** params.
  - `A03` (Last-Stage `768-d` Only — 3-way phase gate, no multi-scale fusion): **`165,631`** params.

## 2. Experiment Matrix & Actual Completed Runs

- **Primary Runs:** **`48 / 48`** (`4` models `[P01, A01, A02, A03]` × `4` frozen folds `[39, 39, 39, 38]` × `3` seeds `[42, 101, 2026]`) executed on CPU `FP32` using [../scripts/run_phase9_proposed.py](../scripts/run_phase9_proposed.py).
- **Inner-CV Tuning Runs:** **`576 / 576`** (`12` inner runs per outer fold), with training-only feature scaling, inverse class weights, and hyperparameter selection (`lr in {0.001, 0.0003}`, `weight_decay in {0.01, 0.1}`).
- **Out-of-Fold Rows & Checkpoints:** **`1,860`** OOF patient rows (`155` unique `DEV_SEEN_POOL` patients × `4` models × `3` seeds) saved in [../results/phase_09/oof_predictions.csv](../results/phase_09/oof_predictions.csv) with `48` verified `.pt` checkpoints.
- **Held-Out Cohorts & Hardware:** `TEST_SEEN (49)`, `TEST_UNSEEN_VENDOR (54)`, `EXT_ACDC_CORE (90)`, and `OOD_NOVEL_PATH (122)` remained locked (**`0` accesses**). Kaggle T4 GPU remains **`UNVERIFIED`**.

## 3. Proposed (`P01`), Ablation (`A01–A03`), and `R01` Calibration Results (`DEV_SEEN_POOL`, `N = 155`)

Values are mean ± std across 3 seeds and 3-seed probability ensemble `[95% stratified bootstrap CI]` ([../results/phase_09/proposed_summary.csv](../results/phase_09/proposed_summary.csv), [../results/phase_08/baseline_summary.csv](../results/phase_08/baseline_summary.csv)):

| Model / Variant | Params | Mean `T*` | BAcc (Mean ± Std) | BAcc 3-Seed Ens [95% CI] | Macro-F1 (Mean ± Std) | Macro-AUROC (Mean ± Std) | NLL (Mean) | Brier (Mean) | ECE (Mean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B04` *(Phase 8 Ref)* | 16,371 | — | `0.4914 ± 0.0326` | `0.5182` `[0.4409, 0.5973]` | `0.4955 ± 0.0313` | `0.6955 ± 0.0054` | `1.1379` | `0.6625` | `0.2073` |
| `B05` *(Primary Comparator)* | 373,011 | — | **`0.5260 ± 0.0029`** | **`0.5382` `[0.4592, 0.6151]`** | **`0.5273 ± 0.0044`** | **`0.7166 ± 0.0051`** | `0.9780` | **`0.5892`** | `0.1327` |
| `P01` (Uncalibrated) | 372,976 | `1.9222` | `0.4982 ± 0.0247` | `0.5031` `[0.4247, 0.5822]` | `0.5019 ± 0.0220` | `0.6842 ± 0.0251` | `1.2689` | `0.6912` | `0.2348` |
| `P01` (`+ R01` Inner-OOF) | 372,976 | `1.9222` | `0.4982 ± 0.0247` | `0.4999` `[0.4213, 0.5798]` | `0.5019 ± 0.0220` | `0.6859 ± 0.0224` | `1.0178` | `0.6204` | `0.1255` |
| `A01` No Gate (Uncal) | 368,476 | `1.9654` | `0.5087 ± 0.0095` | `0.5127` `[0.4351, 0.5933]` | `0.5122 ± 0.0091` | `0.7030 ± 0.0085` | `1.1531` | `0.6615` | `0.2057` |
| `A01` No Gate (`+ R01`) | 368,476 | `1.9654` | `0.5087 ± 0.0095` | `0.5088` `[0.4302, 0.5895]` | `0.5122 ± 0.0091` | `0.7055 ± 0.0027` | **`0.9750`** | `0.5954` | **`0.1090`** |
| `A02` No Diff (Uncal) | 275,819 | `1.8772` | `0.4694 ± 0.0352` | `0.5086` `[0.4316, 0.5865]` | `0.4730 ± 0.0363` | `0.6776 ± 0.0063` | `1.2261` | `0.6925` | `0.2403` |
| `A03` Stage 4 (Uncal) | 165,631 | `2.6049` | `0.4812 ± 0.0073` | `0.4809` `[0.4056, 0.5580]` | `0.4841 ± 0.0071` | `0.6624 ± 0.0084` | `1.3541` | `0.7229` | `0.2563` |

## 4. Paired Statistical Comparisons (`10,000` Stratified Bootstrap Resamples)

From [../results/phase_09/paired_statistical_comparison.csv](../results/phase_09/paired_statistical_comparison.csv) on matched 3-seed ensemble OOF probabilities (`N = 155`):

| Comparison | Tier | Metric | Estimate (`B - A`) | 95% Bootstrap CI | Raw `p` | Holm `p` | McNemar `p` |
|---|---|---|---:|---:|---:|---:|---:|
| `P01_vs_B05` | **Primary** | `balanced_accuracy` | **`-0.0351`** | `[-0.0968, +0.0282]` | `0.2754` | `0.2754` | `0.4049` (`9` vs `14`) |
| `P01_vs_B05` | **Primary** | `macro_f1` | `-0.0324` | `[-0.0918, +0.0285]` | `0.2990` | `0.2990` | `0.4049` |
| `P01_vs_B05` | **Primary** | `macro_auroc` | `-0.0294` | `[-0.0575, -0.0013]` | `0.0418` | `0.0418` | `0.4049` |
| `P01_vs_B04` | Secondary | `balanced_accuracy` | `-0.0151` | `[-0.0637, +0.0331]` | `0.5512` | `1.0000` | `0.7905` |
| `P01_vs_A01` | Secondary | `balanced_accuracy` | `-0.0096` | `[-0.0586, +0.0386]` | `0.7044` | `1.0000` | `1.0000` |
| `P01_vs_A02` | Secondary | `balanced_accuracy` | `-0.0056` | `[-0.0538, +0.0419]` | `0.8176` | `1.0000` | `1.0000` |
| `P01_vs_A03` | Secondary | `balanced_accuracy` | `+0.0222` | `[-0.0342, +0.0795]` | `0.4402` | `1.0000` | `0.6476` |

## 5. Diagnostic Analyses (Per-Class, Gating, Confidence & Vendor Breakdown)

- **Per-Class Performance (`P01` vs `B05`, [../results/phase_09/per_class_metrics.csv](../results/phase_09/per_class_metrics.csv)):** `P01` achieved `NOR` F1 `0.353 ± 0.053` (Sens `0.405`, Spec `0.670`), `DCM` F1 `0.648 ± 0.037` (AUROC `0.805`), and `HCM` F1 `0.505 ± 0.010` (AUROC `0.680`). All `P01` class metrics trail or tie `B05` (`NOR` F1 `0.401`, `DCM` `0.678`, `HCM` `0.503`). On the 3-seed ensemble, `16 / 42` `NOR` cases were predicted `NOR`, `10 / 42` as `DCM`, and `16 / 42` as `HCM`.
- **Gate Distributions & Non-Collapse ([../results/phase_09/gating_analysis.csv](../results/phase_09/gating_analysis.csv)):** Gates did not collapse (`P01` normalized Shannon entropy `= 0.968` for stage gates, `0.980–0.995` for phase gates), staying near uniform (`stage_0..4` means `[0.183, 0.191, 0.199, 0.205, 0.222]`; `ED/ES/DIFF` means `[0.33, 0.33, 0.34]`).
- **Confidence Separation (`P01`):** Mean predicted max confidence was slightly higher on correct vs incorrect patients both before (`0.7198` vs `0.6824`) and after `R01` (`0.6013` vs `0.5718`).
- **Dev-Only Vendor Breakdown (Confounded with Clinical Center — Exploratory Only):** On `DEV_SEEN_POOL` `P01` ensemble: Vendor `A` / Center 1 (`N = 71`) `BAcc = 0.5289` (`Macro-AUROC = 0.7053`); Vendor `B` / Centers 2–3 (`N = 84`) `BAcc = 0.4922` (`Macro-AUROC = 0.6726`). No causal vendor claim can be made due to center confounding.
- **`R01` Calibration Efficacy ([../src/evaluation/calibration.py](../src/evaluation/calibration.py)):** Fitting scalar `T*` strictly on `outer_train` inner-OOF logits (no `outer_val` leakage) reduced `P01` `NLL` (`1.2689 -> 1.0178`), `Brier` (`0.6912 -> 0.6204`), and **`ECE` (`0.2348 -> 0.1255`)**, and reduced `A01` `ECE` (`0.2057 -> 0.1090`, `NLL = 0.9750`), while keeping discrimination unchanged (`BAcc` unchanged per seed).

## 6. Computational Efficiency, Figures & Verification Tests

- **Computational Efficiency ([../results/phase_09/training_efficiency.csv](../results/phase_09/training_efficiency.csv)):** Total wall time **`2342.56 s` (`39.04 min`)** (`P01`: `513.96 s` / `42.83 s` per fold / `0.1411 ms` per patient; `A01`: `441.06 s`; `A02`: `655.95 s`; `A03`: `302.52 s`).
- **Generated Figures (`18` files — `9` PNG 300 DPI + `9` SVG under `figures/phase_09/`):** `fig01_p01_architecture` through `fig09_efficiency_parameters`.
- **Verification (`6 / 6 PASSED`):** `.\.venv\Scripts\python.exe -m pytest -v tests/test_phase9_proposed.py tests/test_phase9_artifacts.py` -> **`6 passed in 98.53s (0:01:38)`**, verifying parameter lock (`0.0094%` match), gate normalization & gradient flow, zero-leakage `TemperatureScaler`, Holm–Bonferroni exactness, smoke pipeline, `1,860` OOF row completeness, immutable SHA-256 hashes, and exact CSV metric parity.

## 7. Scientific Interpretation & Limitations

- **Why `P01` Did Not Beat `B05` (Honest Negative Development Finding):**
  1. **Architectural bottleneck:** `B05` projects all `4,464` `[ED, ES, ES-ED]` features directly into a dense `80-d` hidden representation (`Linear(4464, 80)`), permitting unrestricted cross-stage and cross-phase mixing, whereas `P01` isolates each stage in separate `64-d` subspaces before a weak residual path (`gamma` initialized at `0.1`) and a narrow `120-d` bottleneck.
  2. **High-entropy sample-dependent gating on small `N`:** With `~116–117` training patients per fold, softmax gating layers (`3,840 + 1,605` parameters) did not collapse, yet remained noisy (`normalized entropy ~0.97–0.99`), increasing logit variance (`uncalibrated NLL 1.2689` vs `A01 1.1531` vs `B05 0.9780`). Notice **`A01` (uniform fusion without adaptive gates)** beat `P01` (`0.5087` vs `0.4982` BAcc; `0.7030` vs `0.6842` AUROC), while `A02` (`0.4694` BAcc) and `A03` (`0.4812` BAcc) confirmed that both explicit `ES - ED` differences and multi-scale stages `0..4` contribute positively over omitting them.
- **Limitations:** Findings remain exploratory on `DEV_SEEN_POOL` (`N = 155`); `B05` vs `P01` robustness under real scanner shift (`TEST_UNSEEN_VENDOR`), external hospital shift (`EXT_ACDC_CORE`), limited-label scarcity (`10%–50%`), and novel-pathology OOD rejection (`OOD_NOVEL_PATH`) remains unmeasured until Phase 10.

## 8. Acceptance Decisions & Phase 10 Recommendations

- **Technical Acceptance Decision:** **`PASS`** — Complete experimental matrix (`48` primary + `576` inner-CV runs), reproducible checkpoints, zero held-out access, validated statistics, and `6/6` behavioral/artifact tests satisfied.
- **Scientific Hypothesis Assessment:** **`INFERIOR PERFORMANCE`** on `DEV_SEEN_POOL` relative to parameter-matched `B05` (`Delta-BAcc = -0.0351`, `p = 0.2754`; `Delta-Macro-AUROC = -0.0294`, `p = 0.0418`), whereas **`R01` validation-only temperature scaling** delivered consistent reliability gains (`P01 ECE: 0.2348 -> 0.1255`; `A01 ECE: 0.2057 -> 0.1090`).
- **Recommended Phase 10 Plan:** Do **not** redesign `P01` using held-out cohorts; instead carry forward frozen `B04`, `B05` (strongest MLP baseline), `P01` (pre-registered proposed adapter), and `A01` (uniform multi-scale adapter ablation) paired with **`R01` calibration** to test **generalization, limited-label efficiency (`10%–50%`), unseen-vendor shift (`TEST_UNSEEN_VENDOR`), external hospital (`EXT_ACDC_CORE`), and open-set rejection (`OOD_NOVEL_PATH`)** under the locked Phase 10 protocol.
