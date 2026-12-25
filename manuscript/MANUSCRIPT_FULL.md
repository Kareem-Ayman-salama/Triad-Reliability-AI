# Mask-Free Motion-Guided Localization Rescues Cross-Hospital Generalization of Frozen 3D MRI Foundation Models: A Locked Multi-Vendor and Reliability Audit

**Target Journal:** *Medical Image Analysis* (Elsevier, Q1) — Official Elsevier `elsarticle` LaTeX source in [main.tex](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/main.tex) + [references.bib](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/references.bib)  
**Authors:**
1. **Sara Sweidan\*** — Assoc. Prof. of Artificial Intelligence, Artificial Intelligence Department, Faculty of Computers and Artificial Intelligence, Benha University, Benha, Egypt (`Sweidan_ds@fci.bu.edu.eg`)
2. **Hossam Fakher** — Artificial Intelligence Department, Faculty of Computers and Artificial Intelligence, Benha University, Benha, Egypt (`Hossam.fakher@fci.bu.edu.eg`)
3. **Maha Otman** — Artificial Intelligence Department, Faculty of Computers and Artificial Intelligence, Benha University, Benha, Egypt
4. **Abdelaziz Faramawy** — Artificial Intelligence Department, Faculty of Computers and Artificial Intelligence, Benha University, Benha, Egypt
5. **Kareem A. Salama\*** — Artificial Intelligence Department, Faculty of Computers and Artificial Intelligence, Benha University, Benha, Egypt (`Kareemayman@fci.bu.edu.eg`)

**Public Code Repository:** https://github.com/Kareem-Ayman-salama/Triad-Reliability-AI

---

## Highlights (*Medical Image Analysis* Mandatory Summary — ≤ 85 chars each)

- Locked external audit of frozen Triad vs. UKB cardiac FM CineMA on 470 CMR patients.
- Confounded DEV favored static 160 mm crops, which collapsed externally on ACDC.
- Mask-free 4D motion ROI + SpatialStd reached 0.667 BAcc and 0.907 AUROC on ACDC.
- Generalist frozen Triad (0 CMR pretrain) beat frozen CineMA by +26.7 pp on ACDC.
- Softmax OOD failed universally; hospital shift saturated feature OOD thresholds.

---

## Structured Abstract

**Background and Objective:** Three-dimensional MRI foundation models such as Triad promise parameter-efficient transfer across organs and scanners, yet their cross-hospital reliability under realistic mask-free deployment, site-label confounding, unseen scanner vendors, and unmodeled pathologies remains poorly characterized. We conducted a cryptographically locked external validation study auditing frozen Triad representations in multi-center cine cardiac MRI (CMR) cardiomyopathy classification and benchmarking them against the domain-specific UK Biobank cardiac foundation model CineMA.

**Methods:** Across 470 patients (940 ED/ES volumes) from M&Ms and ACDC, five strict patient-level partitions were frozen prior to evaluation: `DEV_SEEN_POOL` ($n=155$), `TEST_SEEN` ($n=49$), `TEST_UNSEEN_VENDOR` ($n=54$, GE/Canon), `EXT_ACDC_CORE` ($n=90$), and `OOD_NOVEL_PATH` ($n=122$). Twelve models were locked under Protocol v3.1 (confirmatory adapter `P01` vs. capacity-matched MLP `B05`, shortcut controls `Metadata_Only_M05` and `Header_Geometry_Only`, coarse `C01`, static `160 mm` `A2/A4/A6`, high-resolution `96³` `C02`, and mask-free 4D cine motion-guided ROI + `SpatialStd` `C04`/`C05b`). In a pre-registered Phase 10.5 extension (`10.5-v1.0`), we audited mechanistic cardiac off-centering, limited-label scarcity (`10%–100%`), exploratory feature-space OOD detectors (`Mahalanobis`, `Cosine k-NN`, `PCA Subspace Residual`), and frozen UK Biobank `CineMA` (`89.5M` params, `74,916` CMR studies, `0%` M&Ms/ACDC overlap) under identical mask-free preprocessing and validation-only temperature scaling (`R01`).

**Results:** The confirmatory hypothesis (`P01` vs. `B05` on coarse `C01`) was falsified across all held-out cohorts (Holm McNemar $p \ge 0.277$), with both collapsing to chance on external ACDC (BAcc `0.2333–0.3111`). Site-label confounding in M&Ms (`Cramér's V = 0.5173`) caused metadata-only (`0.5397 → 0.3333`) and header-geometry-only (`0.5718 → 0.2222`) models to collapse externally while reversing development-vs-external rankings: static `160 mm` (`A6`) won on confounded DEV (`0.6516` vs. `0.5817`) but collapsed externally (`0.4111`), whereas mask-free motion-guided ROI + `SpatialStd` (`C05b`) rose to **`0.6667` BAcc** (`95% CI [0.5778, 0.7556]`, macro-AUROC `0.8589`, NLL `0.8274`; `+25.6 pp` vs. `A6`, McNemar $p = 0.000191$; `+35.6 pp` vs. `C01`, $p = 1.4 \times 10^{-5}$), and `C04` achieved **`0.9067` macro-AUROC**. Strikingly, frozen generalist Triad `C05b` (`0` cardiac pretraining, `4.8×` smaller) outperformed frozen UKB `CineMA` by **`+26.67 pp` BAcc** (`0.6667` vs. `0.4000`, Holm McNemar $p = 0.000171$, Holm Wilcoxon NLL $p = 0.00792$) on external ACDC due to `CineMA`'s `DCM` prior collapse (`77/90 = 85.6%` predicted `DCM`). Under limited labels, static `A6` and `C01` exhibited shortcut-amplifying negative external scaling (`50% → 100%` degraded ACDC `0.4852 → 0.4000`), whereas `C05b` scaled monotonically (`0.4408` at `10%` → `0.6667` at `100%`). Mechanistically, unseen Vendor D exhibited `40.85 mm` cardiac off-centering (`63.0% > 30 mm` across unseen vendors vs. `17.4%` DEV), explaining net rescues (`+23/90` ACDC, `+6/54` unseen vendor). Finally, softmax OOD failed universally (`0.42–0.63`); exploratory PCA Subspace Residual / Cosine k-NN lifted in-domain M&Ms OOD `+15–27 pp` (`CineMA 0.7166`, `Triad C04 0.6399`), yet DEV-fitted operating quantiles saturated (`92%–100%` rejection) under hospital covariate shift.

**Conclusions:** Mask-free anatomical localization and spatial-dispersion pooling—not heavier downstream adapters or domain-matched pretraining alone—govern cross-hospital generalization of frozen 3D MRI foundation models under site-confounded development data. Persistent unseen-vendor miscalibration (`ECE 0.24–0.33`) and covariate-shift saturation of OOD thresholds preclude autonomous clinical deployment without target-site calibration and anomaly safeguards.

---

## Manuscript Structure & Curated Main Figures

- **Section 1 — Introduction:** Generalist vs. cardiac 3D MRI foundation models; 4 clinical reliability gaps (oracle masks, site/geometry shortcuts, unlocked adapter bias, calibration/OOD blind spots).
- **Section 2 — Related Work:** Triad (2026), CineMA (2026), Decipher-MR, Med-DualLoRA, multi-scanner shift, calibration, and feature-space OOD.
- **Section 3 — Materials and Methods:** Frozen partitions (`N=470`), byte-exact 4D ACDC parity (`150/150`), label-blind 940-volume voxel deduplication, mask-free 4D cine motion-energy ROI formulation, Triad & CineMA frozen probes, `R01`, `E04`, exploratory `R02`, and 10,000-resample stratified bootstrap + Holm–Bonferroni testing.
- **Section 4 — Results:**
  - **Table 1:** Frozen cohort partitions (`N=470`).
  - **Table 2:** Locked Phase 10 external performance across all 12 models.
  - **Table 3:** Head-to-head Generalist Frozen Triad vs. Frozen UKB CineMA (`J01`).
  - **Table 4:** Limited-label scarcity curve (`E04`, `10%–100%`).
  - **Table 5:** Matched-domain OOD detection (Softmax `R01` vs. Exploratory Feature-Space `R02`).
  - **Figure 1 (Methodology Block Diagram):** [fig1_methodology_block_diagram.png](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/figures/fig1_methodology_block_diagram.png)
  - **Figure 2 (Qualitative De-Identified CMR Slices & Motion ROI):** [fig2_qualitative_cmr_roi_examples.png](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/figures/fig2_qualitative_cmr_roi_examples.png)
  - **Figure 3:** [fig1_study_design.png](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/figures/fig1_study_design.png)
  - **Figure 4:** [fig2_dev_to_external_reversal.png](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/figures/fig2_dev_to_external_reversal.png)
  - **Figure 5:** [fig3_roi_mechanics_and_rescue.png](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/figures/fig3_roi_mechanics_and_rescue.png)
  - **Figure 6:** [fig4_triad_vs_cinema_j01.png](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/figures/fig4_triad_vs_cinema_j01.png)
  - **Figure 7:** [fig5_e04_limited_label_curves.png](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/figures/fig5_e04_limited_label_curves.png)
  - **Figure 8:** [fig6_unseen_vendor_shift_and_domain_dist.png](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/figures/fig6_unseen_vendor_shift_and_domain_dist.png)
  - **Figure 9:** [fig7_feature_space_ood_dissociation.png](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/figures/fig7_feature_space_ood_dissociation.png)
- **Section 5 — Discussion & Limitations:** 4 core scientific takeaways + 6 transparent methodological limitations.
- **Section 6 — Conclusion, Competing Interests, Data/Code/Ethics, & Generative AI Disclosure.**

*(Complete publication-formatted prose, equations, tables, and BibTeX citations are maintained authoritatively in [manuscript/main.tex](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/main.tex).)*
