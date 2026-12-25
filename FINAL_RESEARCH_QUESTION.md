# Final Research Question & Hypotheses

## 1. Refined Research Title

**Reliability-Aware Multi-Scale Parameter-Efficient Adaptation of 3D MRI Foundation Models Under Limited Labels and Multi-Vendor Domain Shifts**

## 2. Primary Research Question

> **RQ:** *Can a lightweight, geometry-preserving multi-scale phase adapter trained on cached representations from a frozen 3D MRI foundation model (Triad) simultaneously improve patient-level classification performance under scarce labeled data (10%–100%) and enable calibrated, risk-reducing selective prediction across unseen MRI vendors, external clinical cohorts, and unmodeled cardiac pathologies?*

## 3. Specific Sub-Questions & Testable Hypotheses

- **RQ1 (Multi-Scale & Multi-Phase Adaptation Under Label Scarcity):** Does adaptive gating across Triad's 5 hierarchical encoder scales (`1488-d`) and paired cardiac phases (`ED`, `ES`, `ES - ED`) significantly outperform last-layer frozen linear probing (`B03`), standard MLP probing (`B04`), matched-parameter bottleneck adapters (`B05`), and task-trained 3D CNN/Swin baselines (`B01`/`B02`) across 10%, 25%, 50%, and 100% labeled patient budgets?
- **RQ2 (Multi-Vendor & External-Hospital Generalization):** Under real scanner/vendor domain shifts (`M&Ms` Siemens/Philips -> GE/Canon) and external hospital transfer (`M&Ms` -> `ACDC`), does spectrally regularized residual adaptation preserve cross-cohort balanced accuracy and probability calibration (ECE, Brier, NLL) better than unconstrained MLP/adapter fine-tuning?
- **RQ3 (Selective Prediction & Novel-Pathology Abstention):** Does coupling validation-calibrated predictive confidence with adapted feature-manifold distance (`Mahalanobis / Cosine-Prototype`) significantly lower the Area Under the Risk–Coverage Curve (AURC) and improve novel-pathology OOD detection (`ACDC MINF/RV` and `M&Ms HHD/ARV/Other`) compared to raw softmax entropy and post-hoc temperature scaling alone?
- **RQ4 (Efficiency):** Can the entire adaptation, calibration, and inference pipeline run within **NVIDIA Tesla T4 (16 GB VRAM)** constraints using **< 10% trainable parameters** relative to the full `Swin-B` backbone (`18.64M` params) and fast cached-feature training?

## 4. Pre-Specified Primary Outcomes

- **Primary Discrimination Outcome:** Patient-level **Balanced Accuracy** and **Macro-AUROC** (with 95% patient-level bootstrap confidence intervals) across in-distribution test, unseen-vendor shift, and external `ACDC` cohort.
- **Primary Reliability Outcome:** **Area Under the Risk–Coverage Curve (AURC)** and **Expected Calibration Error (ECE)** on validation-calibrated probabilities, alongside **Balanced Accuracy @ 70% & 80% coverage** and **AUROC for novel-pathology OOD rejection**.
