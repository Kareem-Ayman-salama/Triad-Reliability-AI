# Triad-Reliability-AI

**Mask-Free Motion-Guided Localization Rescues Cross-Hospital Generalization of Frozen 3D MRI Foundation Models: A Locked Multi-Vendor and Reliability Audit**

[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](#environment-setup)
[![Reproducibility: CPU FP32](https://img.shields.io/badge/Compute-CPU%20FP32%20Reproducible-orange.svg)](#reproducing-results)
[![Tests: 15/15 Passing](https://img.shields.io/badge/Verification-15%2F15%20Pytest%20Passing-brightgreen.svg)](#verification-tests)

> **Retrospective Methodological Research Notice:** This repository accompanies our manuscript submitted to *Medical Image Analysis*. All experiments use retrospective, publicly available, de-identified cardiac MRI benchmarks (M&Ms and ACDC) strictly for non-commercial academic research. Raw MRI volumes, ground-truth segmentation masks, and private per-patient prediction tables are **excluded** from this repository in compliance with dataset licensing and privacy policies. Current calibration and OOD performance explicitly **do not** support autonomous clinical deployment.

---

## Core Scientific Findings

Across **470 multi-center cardiac MRI patients (940 ED/ES volumes)** from **M&Ms** and **ACDC** under a cryptographically locked external validation protocol (`Protocol v3.1` + pre-registered `Phase 10.5` extension):

1. **Honest Confirmatory Falsification (`P01` vs. `B05`):** Our initial 373K-parameter phase-aware adapter (`P01`) failed to outperform a capacity-matched MLP (`B05`) on coarse `256 mm` Triad features across all held-out cohorts (Holm McNemar $p \ge 0.277$), with both collapsing to chance on independent external ACDC (`0.2333–0.3111` BAcc).
2. **Site-Label Confounding & Complete DEV-to-External Reversal:** M&Ms development data exhibit severe site-pathology confounding (Cramér's $V=0.5173$), causing `Metadata_Only` (`0.5397 → 0.3333`) and `Header_Geometry_Only` (`0.5718 → 0.2222`) to collapse externally. Static centered `160 mm` crops (`A6`) won on confounded DEV (`0.6516`) but collapsed on external ACDC (`0.4111`), whereas **mask-free 4D cine motion-guided cardiac ROI localization + `SpatialStd` (`C05b`/`C04`)** rescued external ACDC performance to **`0.6667` BAcc** (`95% CI [0.578, 0.756]`, **`0.8589` AUROC**, `+25.6 pp` vs. static `A6`, $p=0.000191$; `+35.6 pp` vs. coarse `C01`, $p=1.4\times 10^{-5}$) and **`0.9067` macro-AUROC** (`C04`) with **zero backbone fine-tuning**.
3. **Generalist Frozen Triad (`0` CMR Pretraining, `18.6M`) Outperforms Frozen UKB Cardiac `CineMA` (`74,916` CMR Studies, `89.5M`) Under Hospital Shift:** Under identical mask-free localization and frozen probing, generalist Triad `C05b` beat frozen UK Biobank `CineMA` on external ACDC by **`+26.67 pp` BAcc** (`0.6667` vs. `0.4000`, Holm McNemar $p=0.000171$, Holm Wilcoxon NLL $p=0.00792$) because single-scanner UKB `CineMA` features suffered severe `DCM` prior collapse (`77/90 = 85.6%` predicted `DCM`).
4. **Limited-Label Negative Scaling (`E04`):** Increasing confounded M&Ms training labels (`50% → 100%`) *degraded* external ACDC performance for static `A6` (`0.4852 → 0.4000`), whereas motion-localized `C05b` scaled monotonically (`0.4408` at `10%` ≈ 12 pts/fold → `0.6667` at `100%`).
5. **Sobering Reliability & OOD Safety Limits:** Softmax OOD detection failed universally (`0.42–0.63` AUROC) across both Triad and CineMA. Exploratory DEV-fitted `PCA Subspace Residual` / `Cosine k-NN` lifted in-domain M&Ms OOD by `+15–27 pp` (`CineMA 0.7166`, `Triad C04 0.6399`), yet DEV-fitted operating quantiles saturated (`92%–100%` rejection) under external ACDC hospital shift.

---

## Summary Benchmark Table (DEV-Only `R01` Calibrated, Mask-Free)

| Model | Backbone (Pretraining) | `DEV_SEEN` (155) BAcc | `TEST_SEEN` (49) BAcc | `UNSEEN_VENDOR` (54) BAcc (ECE) | **`EXT_ACDC_CORE` (90) BAcc `[95% CI]` (AUROC \| NLL)** |
|---|---|---:|---:|---:|---:|
| **`C05b_ROI_GAP_STD` (Motion)** | Triad-SwinB (`0` CMR, `18.6M`) | 0.5817 | 0.6521 | 0.5600 (0.289) | **0.6667 `[0.578, 0.756]`** (0.8589 \| **0.8274**) |
| **`C04_ROI_STD` (Motion)** | Triad-SwinB (`0` CMR, `18.6M`) | 0.6091 | 0.6085 | 0.5000 (0.266) | 0.5667 `[0.489, 0.644]` (**0.9067** \| 0.8487) |
| `A6_160mm_Mid_GAP_STD` (Static) | Triad-SwinB (`0` CMR, `18.6M`) | 0.6516 | 0.4788 | 0.4767 (0.332) | 0.4111 `[0.333, 0.489]` (0.7635 \| 1.1059) |
| `C01_GAP_4464` (Coarse 256 mm) | Triad-SwinB (`0` CMR, `18.6M`) | 0.5279 | 0.5899 | 0.4767 (0.288) | 0.3111 `[0.222, 0.400]` (0.5452 \| 1.1306) |
| `P01` (Phase-Aware Adapter) | Triad-SwinB (`0` CMR, `18.6M`) | 0.4999 | 0.5860 | 0.4933 (0.239) | 0.2333 `[0.156, 0.311]` (0.4941 \| 1.2189) |
| `CineMA_motion192_CLS_GAP` | CineMA ConvViT (`75k` UKB, `89.5M`) | 0.6431 | 0.6151 | 0.5467 (**0.141**) | 0.4778 `[0.389, 0.567]` (0.7585 \| 0.9907) |
| `CineMA_motion192_GAP_STD` | CineMA ConvViT (`75k` UKB, `89.5M`) | **0.6764** | 0.6601 | **0.6033** (0.241) | 0.4000 `[0.344, 0.456]` (0.7893 \| 1.0822) |
| `Metadata_Only_M05` (Shortcut) | Vendor + Center One-Hot | 0.5397 | 0.5278 | 0.3333 (0.215) | 0.3333 `[0.333, 0.333]` (0.5000 \| 1.1038) |
| `Header_Geometry_Only` (Shortcut) | 5 NIfTI Header Features | 0.5718 | 0.4444 | 0.3900 (0.362) | 0.2222 `[0.144, 0.300]` (0.5339 \| 1.1753) |

---

## Repository Structure

```text
Triad-Reliability-AI/
├── manuscript/                     # Publication-ready Q1 submission package (MedIA LaTeX + MD)
│   ├── main.tex                    # Elsevier elsarticle LaTeX manuscript
│   ├── references.bib              # Verified BibTeX bibliography
│   ├── MANUSCRIPT_FULL.md          # Clean Markdown reading copy
│   ├── SUPPLEMENTARY_MATERIAL.md   # Cryptographic hashes, deduplication sensitivity & S1–S5
│   ├── CLAIM_2024_Checklist.csv    # Completed CLAIM 2024 compliance checklist
│   ├── TRIPOD_AI_Checklist.csv     # Completed TRIPOD+AI compliance checklist
│   ├── COVER_LETTER_MEDIA.md       # Cover letter for Medical Image Analysis
│   └── figures/                    # 7 curated main figures + 5 supplementary figures (PNG + SVG)
├── configs/                        # Frozen YAML experiment & protocol configurations
├── src/                            # Modular data, mask-free ROI, feature extraction, models & eval code
├── scripts/                        # End-to-end executable pipelines (Phases 7–10.5)
├── tests/                          # Automated behavioral, leakage, and integrity pytest suites
├── results/                        # Aggregate verified CSV/JSON tables (0 raw PIDs in Phase 10/10.5)
├── figures/                        # Full phase figure archives (300 DPI PNG + vector SVG)
├── notebooks/                      # Executed reproducibility notebooks (Phases 9.5, 9.7, 10)
├── reports/                        # Incremental phase reports (Phases 6–10.5)
├── FINAL_COHORT_MANIFEST.csv       # Frozen 470-patient partition manifest (SHA-256 verified)
├── requirements.txt                # Exact pinned Python environment
└── CITATION.cff                    # Machine-readable citation metadata
```

---

## Environment Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Pinned Third-Party Repositories & Pretrained Checkpoints (Not Bundled)

Clone the exact pinned upstream commits into `third_party/`:

```bash
git clone https://github.com/wangshansong1/Triad.git third_party/Triad
git -C third_party/Triad checkout d05cc1d

git clone https://github.com/mathpluscode/CineMA.git third_party/CineMA
git -C third_party/CineMA checkout c10daa1d93f0ea28d8b9ad9206b0f673d25805c1
```

Expected SHA-256 checksums for official pretrained weights (place under `checkpoints/`):

| Checkpoint | Source | Expected SHA-256 |
|---|---|---|
| `Triad-SwinB-SimMIM.pth` | `wangshansong1/Triad` official release | `d4dd7fcb510b886ac15094ea129cefad5718476935617db158b144f0b6d21922` |
| `cinema_pretrained.safetensors` | `mathpluscode/CineMA` (`pretrained/cinema.safetensors`, MIT) | `a841b7e9300d60ea8feb73e3a7d8c60ddedc1d1d49ec1049ebfcfa337c5d5590` |
| `FINAL_COHORT_MANIFEST.csv` | Frozen in this repository | `6651b514efbd2a2383c90b56fd10a10a85623f8ee31b4930a59ef297c558b9bc` |

---

## Reproducing Results (CPU FP32)

1. **Acquire authorized raw uncropped M&Ms and ACDC 4D cine NIfTI volumes** (zero GT masks used in inference):
   - M&Ms Challenge: https://www.ub.edu/mnms/ (Campello et al., *IEEE TMI* 2021)
   - ACDC Challenge: https://www.creatis.insa-lyon.fr/Challenge/acdc/ (Bernard et al., *IEEE TMI* 2018)
2. **Execute locked Phase 10 verification (dry-run or full locked execution):**
   ```bash
   python scripts/run_phase10_locked_v3_1.py --dry-run
   python scripts/run_phase10_locked_v3_1.py --execute-locked-phase10
   ```
3. **Execute Phase 10.5 Q1 extension (WP1 Mechanistic, WP2 Feature OOD, WP3 E04 Limited Labels, WP4 Frozen CineMA):**
   ```bash
   python scripts/phase10_5_wp1_mechanistic.py
   python scripts/phase10_5_wp2_feature_ood.py
   python scripts/phase10_5_wp3_limited_labels.py
   python scripts/phase10_5_wp4_cinema_j01.py --variants motion192 --workers 2 --threads-per-worker 3
   python scripts/generate_phase10_5_figures.py
   ```

## Verification Tests

Run the automated behavioral, leakage, and artifact integrity test suites:

```bash
pytest tests/test_phase10_locked_v3_1.py tests/test_phase10_5_q1_strengthening.py -v
```

*(Verified `15/15 passed` on CPU FP32.)*

---

## Citation

If you use this code, mask-free 4D cine ROI pipeline, or locked benchmark protocol, please cite this work along with the original Triad, CineMA, M&Ms, and ACDC papers:

```bibtex
@article{sweidan2026triad_reliability,
  title   = {Mask-Free Motion-Guided Localization Rescues Cross-Hospital Generalization of Frozen 3D MRI Foundation Models: A Locked Multi-Vendor and Reliability Audit},
  author  = {Sweidan, Sara and Fakher, Hossam and Otman, Maha and Faramawy, Abdelaziz and Salama, Kareem A.},
  journal = {Submitted to Medical Image Analysis},
  year    = {2026},
  url     = {https://github.com/Kareem-Ayman-salama/Triad-Reliability-AI}
}
```

## Licensing & AI-Assistance Disclosure

- **Original code in this repository:** Released under the [MIT License](LICENSE).
- **Datasets & Upstream Models:** M&Ms and ACDC are governed by their respective non-commercial academic licenses (see [DATA_LICENSE_REPORT.md](DATA_LICENSE_REPORT.md)); Triad and CineMA remain governed by their upstream MIT/Apache licenses.
- **Generative AI Disclosure:** Authorized AI-assisted engineering and manuscript editing were used under researcher oversight; every reported metric, SHA-256 checksum, and statistical test is verified directly against executable code and saved outputs.
