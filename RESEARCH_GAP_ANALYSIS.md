# Research Gap Analysis

Synthesizing findings from the published 2026 Triad study (`PMC13195526`) and our 2025–2026 literature review identifies four concrete, verified research gaps.

## Gap 1 — The Frozen-vs-Fine-Tuned Reliability Dilemma in 3D MRI Foundation Models
- **Evidence:** Triad (`wang2026triad`) suffers an **-8.79% accuracy drop** when frozen (`-LP` 86.36% vs `-F` 95.15% on ADNI) and struggles on out-of-domain MRI (`LLD-MMRI`). Yet `Navarro González et al. (2026)` show that full fine-tuning undermines cross-scanner consistency relative to frozen embeddings, and full 3D fine-tuning is prone to overfitting under limited labels (10%–50%) and infeasible under tight GPU budgets.
- **Gap:** Standard Triad classification pools only the final stage (`768-d`), discarding the multi-scale hierarchical features (`[48, 96, 192, 384, 768]`, `1488-d`) and multi-phase temporal contrast (e.g., ED vs. ES cardiac dynamics) that lightweight frozen-feature adapters could exploit without corrupting pretrained weights.

## Gap 2 — Failure of Post-Hoc Softmax Selective Prediction Under Domain Shift and Unseen Pathologies
- **Evidence:** `Lechuga López et al. (2026)` and `Mehrtens et al. (2023)` demonstrate that standard softmax entropy/confidence produces **class-dependent miscalibration** and overconfident errors under clinical shift, while `Aperstein et al. (2026)` highlight the necessity of calibrated risk–coverage evaluation with balanced metrics. Meanwhile, Triad's classification benchmark (`wang2026triad`) omits calibration (ECE, Brier, NLL), uncertainty, and abstention altogether.
- **Gap:** Post-hoc logit scaling (`T`-scaling) alone cannot detect covariate or semantic novelty shifts when features drift in an unregularized adapter embedding space. There is a need for **distance/geometry-preserving lightweight adaptation coupled with dual predictive-and-feature-density reliability scoring** for safe abstention across unseen scanners and novel unmodeled pathologies.

## Gap 3 — Lack of Controlled Limited-Label + Multi-Vendor + External-Hospital + Novel-Pathology Validation for Triad
- **Evidence:** Triad's authors explicitly note in Section 5 that *"a fully controlled analysis of scanner- or protocol-specific generalization remains challenging"* and acknowledge poor minority-class generalization under class imbalance. While `Med-DualLoRA (2026)` studies federated LoRA on cardiac MRI (`ACDC` + `M&Ms`), it is a non-peer-reviewed preprint using a cardiac-specific FM, omits calibration/uncertainty/abstention, and does not evaluate limited-label regimes (10%/25%/50%).
- **Gap:** No systematic, patient-level, leak-free evaluation exists examining how Triad adapts across **label scarcity (10%–100%)**, **multi-vendor shift (Siemens/Philips -> GE/Canon)**, **independent external hospitals (`M&Ms` -> `ACDC`)**, and **unseen clinical pathologies (`MINF`, `RV`, `HHD/ARV`)**.

---

## Candidate Contribution Evaluation Matrix

| Candidate Contribution | Scientific Novelty | Implementation Difficulty | Data Availability | GPU Req. (Kaggle T4) | Experimental Complexity | Literature Relevance | Publication Potential | Risk of Insufficient Novelty |
|---|---|---|---|---|---|---|---|---|
| **C1: Geometry-Preserving Multi-Scale Phase Adapter + Dual Predictive/Feature-Density Selective Abstention** | High (unifies multi-scale/phase frozen adaptation with dual-evidence OOD & miscalibration rejection) | Low–Moderate (operates on cached multi-scale Triad features; <1M trainable params) | High (`M&Ms` + `ACDC` verified) | Very Low (~1–2 GB VRAM with cached features; fits T4 easily) | Moderate & focused | High (addresses Gaps 1, 2, 3 directly) | Strong Q1/Q2 (*MedIA*, *IEEE JBHI*, *Comput. Biol. Med.*, *Sci. Rep.*) | Low (if benchmarked against matched-param adapters & post-hoc baselines) |
| **C2: Naive Bottleneck Adapter + Standard Post-Hoc Temperature Scaling** | Low | Very Low | High | Very Low | Low | Moderate | Weak (incremental combination) | **HIGH** — fails novelty check |
| **C3: Full LoRA Fine-Tuning inside 3D Swin-B Blocks + Deep Ensembles** | Moderate | High (3D Swin window/checkpointing + 5x ensemble cost) | High | High (tight for T4 16GB & 12h session limits) | High | High | Moderate | Moderate (`Med-DualLoRA` already tests LoRA on ACDC+M&Ms) |
| **C4: Synthetic Augmentation + Test-Time Adaptation (TTA)** | Moderate | Moderate | High | Moderate | High (requires source-free TTA assumptions) | Moderate | Moderate | Moderate (diverges from limited-label frozen adaptation focus) |
