# Updated Literature Review & Critical Novelty Assessment

**Assessment Date:** 2026-12-06  
**Scope:** Re-evaluating research novelty of the Triad-based study and `RPM-Adapter` through December 2026 literature, separating genuine gaps from crowded or overstated claims.

---

## 1. Key Late-2025 / 2026 Related Literature (Verified Update)

Beyond the 25 references previously cataloged in [LITERATURE_REVIEW.md](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/LITERATURE_REVIEW.md) and [RELATED_WORK_MATRIX.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/RELATED_WORK_MATRIX.csv), our updated audit identified and verified the following critical 2026 cardiac MRI and reliability works:

| Model / Paper | Publication Status (as of Dec 2026) | Identifier / Source | Relation & Overlap With Proposed Study |
|---|---|---|---|
| **CineMA** (*Fu et al.*) | **Peer-reviewed**, *Communications Medicine* 6:408 (**13 May 2026**) | `10.1038/s43856-026-01636-0` | UKB (`74,916` CMR studies) MAE FM fine-tuned end-to-end on `ACDC` and `M&Ms` for segmentation, EF regression, and CVD classification. **Omits** ECE calibration, risk–coverage (`AURC`), and novel-pathology abstention; uses GT-LV-cropped inputs and `89.5M`-param FT. |
| **Shad et al.** (*Stanford / UPenn*) | **Peer-reviewed**, *Nature Biomedical Engineering* (**Mar 2026**) | `10.1038/s41551-026-01637-3` | Vision-language contrastive foundation model trained on `>19,000` clinical CMR scans with radiology reports, achieving multi-disease classification across external cohorts (`UKB`, `ACDC`). Requires report supervision; omits PEFT frozen-encoder adapters and selective abstention. |
| **Med-DualLoRA** (*Perramon-Llussà et al.*) | **Non-peer-reviewed Preprint**, *arXiv* (**Mar 2026**, MICCAI submission) | `10.48550/arxiv.2603.10967` | Closest PEFT baseline on **ACDC + M&Ms**: applies global/local LoRA on `CineMA` treating vendors as federated clients (`0.768` BAcc, `0.612` specificity). Uses a cardiac FM, **omits** calibration (`ECE`), selective prediction (`AURC`), label-scarcity curves, and non-cardiac generalist FMs (`Triad`). |
| **MR-JEPA** (*arXiv:2608.30975*) & **Heart-JEPA** (*arXiv:2611.40012*) | **Non-peer-reviewed Preprints** (Aug & Nov 2026) | `10.48550/arxiv.2608.30975`; `10.48550/arxiv.2611.40012` | Spatiotemporal JEPA video FMs for multi-view CMR (`10,505` patients in `MR-JEPA`, frozen gated attention achieving `0.868` 4-class macro AUC). Domain-specific pretraining; omit calibration and OOD pathology abstention. |
| **CMRVision** (*arXiv:2609.01308*) | **Non-peer-reviewed Preprint** (Sep 2026) | `10.48550/arxiv.2609.01308` | 2D DINOv3 FM pretrained on `36M` multi-sequence CMR images (`cine/LGE/mapping`). Benchmarks segmentation & view classification, not reliability-aware volumetric PEFT. |
| **Triad** (*Wang et al.*) citers | *Medical Image Analysis* (**May 2026**) | `10.1016/j.media.2026.103992` | No peer-reviewed Triad-based cardiac PEFT/calibration/abstention study detected in OpenAlex citation indexing as of Dec 2026. |
| **Lechuga López et al.** & **Aperstein et al.** | **Peer-reviewed**, *PMLR* (2026) & *Scientific Reports* (2026) | `10.48550/arxiv.2603.02719`; `10.1038/s41598-026-66294-7` | Prove naive softmax confidence fails selective prediction under clinical shift (`Lechuga López`) and formalize quantile/calibrated risk–coverage with balanced metrics (`Aperstein`). Not 3D MRI FMs. |

---

## 2. Critical Reassessment of `RPM-Adapter` Novelty

### 2.1 Claims We Must **REJECT** (Avoid Reviewer Pushback)
1. **Do NOT claim novelty merely for evaluating M&Ms + ACDC CMR classification with a foundation model:** `CineMA` (2026), `Shad et al.` (2026), and `Med-DualLoRA` (2026) already benchmark CMR foundation models on M&Ms and ACDC.
2. **Do NOT claim architectural novelty if the method collapses to *"Bottleneck MLP + Temperature Scaling"*:** Standard residual adapters and post-hoc temperature scaling are established tools. Combining them without demonstrating quantitative superiority over matched baselines fails Q1/Q2 novelty standards.
3. **Do NOT treat spectral norm or Mahalanobis abstention as automatically proven improvements:** Just because *"no identical paper combined Triad + spectral norm + Mahalanobis + ED/ES"* does **NOT** prove novelty or scientific value (`User Task 4 rule`). Each mechanism must justify its existence empirically against clean ablations.

### 2.2 Defensible, Honest Research Positioning (Where Real Scientific Value Lies)

This project investigates a **distinct, practically high-value regime untouched by cardiac-specific FMs (`CineMA`, `CMRVision`, `MR-JEPA`)**: **frozen out-of-organ 3D generalist MRI foundation model adaptation (`Triad`: zero cardiac pretraining) under scarce labels, multi-vendor shifts, and clinical safety constraints on constrained hardware (`1× Kaggle T4`, cached features).**

Specifically, the study addresses **three concrete, testable scientific questions** rather than assuming complexity upfront:

1. **Multi-Scale & Multi-Phase Recovery Without Unfreezing (`P01` vs. `B01–B05`):**
   - Triad's published classifier uses last-stage pooling (`768-d`) and drops `-8.79%` when frozen (`-LP` vs `-F`), whereas `QuickStart.py` exposes multi-scale stages (`1488-d`). For paired cine cardiac MRI (`ED` + `ES`), we test whether **lightweight stage-normalized residual phase adaptation** over `[ED, ES, ES - ED]` recovers structural + contractile cues under `10%–100%` labeled budgets significantly better than single-phase linear probes (`B01`, `B02`), naive `ED+ES` concat (`B03`), raw multi-scale linear (`B04`), and parameter-matched standard MLPs (`B05`).
2. **Validation-Only Calibration Under Scanner & Hospital Shifts (`R01`):**
   - Unlike Triad (accuracy only) and CineMA (no ECE/Brier/NLL), we quantify whether frozen generalist features preserve or lose calibration across unseen MRI vendors (`M&Ms Siemens/Philips -> GE/Canon`) and external centers (`ACDC`), and whether validation-only temperature scaling (`R01`, fitted strictly on seen-vendor validation split!) stabilizes risk estimates without hyperparameter overfitting.
3. **Empirical Hypothesis Testing for Optional Regularization & Distance Abstention (`R02` / `E05`):**
   - **Spectral Normalization / Cosine-Constrained Residual:** *Hypothesis H_spec:* Under limited labels (`10%–25%`), unconstrained MLP adapters drift and become overconfident under `GE/Canon` vendor shift; bounding Lipschitz gain preserves pretrained calibration/AURC. **Retain in final method ONLY if `P01_with_spec` improves validation/shift ECE or AURC over `P01_no_spec` (`E05`).**
   - **Manifold-Distance / Hybrid Abstention (`R02`):** *Hypothesis H_ood:* Validation-scaled softmax confidence fails to reject novel pathologies absent from training (`ACDC MINF/RV`, `M&Ms HHD/ARV/Other`); adding regularized Mahalanobis/cosine prototype distance to the adapted representation improves selective `AURC` and novel-pathology `AUROC` over `R01` entropy/MSP alone. **Retain ONLY if empirically superior to `R01` in `E05`.**

### 2.3 Verdict on Novelty & Publication Viability
- **Course Project (`M.Sc. Advanced AI`):** **STRONGLY DEFENSIBLE** even with the simplified `P01 + R01` core pipeline — clean, hypothesis-driven, reproducible, zero leakage, rigorous statistical testing on real multi-vendor 3D MRI.
- **Q1/Q2 Journal Target (*Computers in Biology and Medicine*, *IEEE JBHI*, *Scientific Reports*, or *Medical Image Analysis*):** **DEFENSIBLE IF AND ONLY IF** (a) preprocessing uses **mask-free raw volumes** (eliminating `viennh2012`/`mathpluscode` GT-LV cropping leakage), (b) **`P01` empirically beats parameter-matched `B05` and single/naive baselines (`B01–B04`)**, (c) **calibration + selective prediction (`R01` / justified `R02`) yields measurable reliability gains across `GE/Canon`, `ACDC`, and `MINF/RV` OOD**, and (d) an optional **frozen/fine-tuned `CineMA` domain-matched reference (`J01`)** contextualizes how closely out-of-organ Triad adaptation closes the cardiac-FM gap.
