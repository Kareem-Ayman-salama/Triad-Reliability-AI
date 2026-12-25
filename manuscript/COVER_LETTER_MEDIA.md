# Cover Letter — *Medical Image Analysis*

**Date:** December 25, 2026  
**To:** Editors-in-Chief, *Medical Image Analysis*  
**Subject:** Manuscript Submission — *"Mask-Free Motion-Guided Localization Rescues Cross-Hospital Generalization of Frozen 3D MRI Foundation Models: A Locked Multi-Vendor and Reliability Audit"*

Dear Editors-in-Chief,

We are pleased to submit our original research manuscript entitled **"Mask-Free Motion-Guided Localization Rescues Cross-Hospital Generalization of Frozen 3D MRI Foundation Models: A Locked Multi-Vendor and Reliability Audit"** for consideration for publication in *Medical Image Analysis*.

Building directly upon **Triad**, recently published in *Medical Image Analysis* (Wang et al., 2026, *MedIA* 110:103992), our study addresses a critical translational question for volumetric medical foundation models: **how reliably do frozen 3D MRI foundation models generalize across unseen scanner vendors, independent hospitals, limited label budgets, and unmodeled pathologies when oracle ground-truth segmentation masks are unavailable at inference?**

To prevent post-hoc tuning bias, we executed a cryptographically locked external validation protocol across **470 multi-center cardiac MRI patients (940 ED/ES volumes)** from M&Ms and ACDC, alongside a pre-registered head-to-head comparison against the 2026 UK Biobank cardiac foundation model **CineMA** (*Communications Medicine*, 2026; 74,916 CMR studies, 89.5M parameters, zero M&Ms/ACDC pretraining overlap). Our study contributes four findings of broad relevance to the *Medical Image Analysis* readership:

1. **Honest Confirmatory Falsification & Shortcut Auditing:** Our initially proposed phase-aware multi-scale adapter (`P01`) failed to outperform a capacity-matched MLP (`B05`) on coarse Triad features, with both collapsing to chance externally on ACDC (`0.2333–0.3111` BAcc). Auditing the M&Ms development cohort exposed strong site-label confounding (Cramér's $V=0.5173$), acquisition-geometry shortcuts, and four previously undocumented upstream public-dataset voxel duplicates.
2. **Complete Development-to-External Reversal via Mask-Free 4D Motion-Guided ROI + `SpatialStd`:** While static centered `160 mm` cropping dominated confounded development CV (`0.6516–0.6762`), it collapsed externally on ACDC (`0.4111–0.4778`). Replacing static framing with a deterministic, mask-free 4D cine motion-guided cardiac crop and spatial standard deviation pooling (`SpatialStd`) rescued external ACDC performance to **`0.6667` BAcc** (`+25.6 pp` vs. static `A6`, McNemar $p=0.000191$; `+35.6 pp` vs. coarse `C01`, $p=1.4 \times 10^{-5}$) and **`0.9067` macro-AUROC** (`C04`) with zero backbone fine-tuning and zero additional encoder FLOPs.
3. **Generalist Frozen Triad Outperforms Frozen 75K-Study Cardiac CineMA Under Hospital Shift:** Under identical mask-free localization and frozen probing, generalist Triad (`18.6M` params, zero cardiac pretraining) outperformed frozen UK Biobank CineMA (`89.5M` params) on external ACDC by **`+26.67 pp` BAcc** (`0.6667` vs. `0.4000`, Holm McNemar $p=0.000171$, Holm Wilcoxon NLL $p=0.00792$) because CineMA's single-scanner UKB features suffered severe `DCM` prior collapse (`77/90` predicted `DCM`) under M&Ms-to-ACDC hospital shift. Furthermore, limited-label curves (`10%–100%`) revealed shortcut-amplifying negative external scaling for static/coarse baselines vs. monotonic positive scaling for motion-localized Triad.
4. **Sobering Reliability & OOD Safety Limits:** Softmax OOD detection failed across both Triad and CineMA (`AUROC 0.42–0.63`). Exploratory feature-space PCA Subspace Residual and Cosine $k$-NN improved in-domain M&Ms OOD by `+15–27 pp` (`CineMA 0.7166`, `Triad C04 0.6399`), yet DEV-fitted operating thresholds saturated (`92%–100%` rejection) under external hospital covariate shift—highlighting critical safeguards required before clinical deployment.

This manuscript is original, has not been published previously, and is not under consideration elsewhere. All experiments are fully reproducible on standard CPU hardware with complete code, frozen protocol manifests, cryptographic SHA-256 verification suites, and CLAIM 2024 / TRIPOD+AI checklists publicly available at https://github.com/Kareem-Ayman-salama/Triad-Reliability-AI.

Thank you for your time and consideration.

Sincerely,  
**Assoc. Prof. Sara Sweidan** (`Sweidan_ds@fci.bu.edu.eg`)  
**Hossam Fakher** (`Hossam.fakher@fci.bu.edu.eg`)  
**Maha Otman**  
**Abdelaziz Faramawy**  
**Kareem A. Salama** (`Kareemayman@fci.bu.edu.eg`)  

Artificial Intelligence Department, Faculty of Computers and Artificial Intelligence  
Benha University, Benha, Egypt
