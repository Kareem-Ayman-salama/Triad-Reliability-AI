# Novelty Verification

## 1. Anti-Triviality Check

Combining an off-the-shelf adapter with post-hoc entropy or temperature scaling **does NOT constitute sufficient scientific novelty**. To ensure a defensible, cohesive contribution suitable for a Q1/Q2 journal, our proposed method directly resolves a coupled failure mechanism documented in 2025–2026 literature:

1. **Why standard linear probing fails:** Dropping frozen multi-scale representations (`Triad` `forward_encs` 1488-d across 5 stages) to a single final-stage linear layer (`768-d`) loses early boundary/wall-thickness cues essential for distinguishing cardiac phenotypes (e.g., myocardial hypertrophy in HCM vs. chamber dilation in DCM) across paired diastole/systole (`ED`/`ES`) phases.
2. **Why naive adapters & full fine-tuning fail reliability:** Unconstrained nonlinear adapters or full fine-tuning distort the pretrained metric geometry (`Navarro González et al., 2026`) and cause overconfident predictions on shifted scanners or unseen pathologies (`Lechuga López et al., 2026`).
3. **Why softmax entropy alone fails selective prediction:** Under vendor shifts and novel pathologies absent during training (`MINF`, `RV`), logits can remain arbitrarily overconfident away from the decision boundary even after scalar temperature scaling.

## 2. Selected Primary and Supporting Contributions

### Primary Contribution (Focused Methodological Innovation)
**Reliability-Preserving Multi-Scale Phase Adapter (RPM-Adapter) with Coupled Logit–Manifold Selective Abstention:**
- **Stage-Gated Residual Phase Adaptation:** Takes frozen Triad multi-scale pooled stage embeddings across paired 3D volumes (`ED`, `ES`, and `ES - ED`), applies lightweight **per-stage normalization + learnable scale-attention gating** and a **spectrally-constrained (Lipschitz-bounded) residual bottleneck** (preventing unbounded feature distortion under limited labels).
- **Dual-Evidence Calibration & Selective Prediction:** Integrates (i) **validation-calibrated class logits** (via temperature / vector scaling fitted strictly on validation data) with (ii) **adapted-manifold Mahalanobis / cosine prototype distance** computed in the spectrally regularized adapter space, yielding a single principled reliability score `S(x)` that rejects both **high-aleatoric boundary ambiguity** (e.g., borderline `HCM` vs `NOR`) and **covariate / unseen-pathology OOD shift** (`GE/Canon` extremes, `ACDC MINF/RV`).

### Supporting Contributions (At Most Two)
1. **SC1 — Systematic Reliability & Label-Scarcity Benchmark for 3D MRI Foundation Models:** Evaluates Triad across **10%, 25%, 50%, 100%** patient-level training budgets, **multi-vendor shift** (`M&Ms` Siemens/Philips -> GE/Canon), **independent external hospital shift** (`M&Ms` -> `ACDC`), and **physical MRI perturbations** (bias field, Rician/Gaussian noise, z-resolution degradation).
2. **SC2 — Clinical Novel-Pathology & Risk–Coverage Evaluation Protocol:** Evaluates selective prediction not only on in-domain errors using **AURC, E-AURC, ECE, Brier, NLL, and Balanced Accuracy at fixed coverage** (with patient-level bootstrap 95% CIs and paired tests), but also on **authentic unseen clinical cardiac pathologies** (`ACDC MINF & RV`, `M&Ms HHD/ARV/Other`) rather than synthetic OOD proxies alone.

## 3. Overlap Verification Against Closest 2025–2026 Works

| Closest Prior Work | What They Do | How Our Work Differs |
|---|---|---|
| **Triad (`Wang et al., MedIA 2026`)** | Pretrains 3D MRI FMs; tests last-layer LP vs full FT using Accuracy only | Explores multi-scale + paired-phase adaptation, PEFT under 10–100% labels, calibration, vendor/hospital shift, and selective abstention |
| **Med-DualLoRA (`Perramon Llussà et al., arXiv 2026`)** | Federated LoRA on a cardiac FM across ACDC + M&Ms | Uses Triad (out-of-organ 3D MRI FM), operates on frozen cached features (no multi-site weight sync), introduces geometry-preserving multi-scale phase adaptation + calibrated selective abstention + unseen-pathology OOD |
| **Lechuga López et al. (`PMLR 2026`)** | Diagnoses selective prediction failures in clinical tabular/multimodal data | Proposes a concrete architectural + calibration solution for 3D volumetric MRI FMs |
| **Aperstein et al. (`Sci. Rep. 2026`)** | Entropy-based selective prediction for 2D chest X-ray DenseNet-121 | Extends calibrated selective prediction to 3D MRI foundation model PEFT, adding adapted feature-space density scoring for novel-pathology rejection |
