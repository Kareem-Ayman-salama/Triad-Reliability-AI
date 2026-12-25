"""Generate publication-grade PDF (via Chrome headless) and editable Word DOCX of the Q1 manuscript.

Includes:
- Complete Elsevier Medical Image Analysis manuscript text (exact parity with manuscript/main.tex)
- All 5 formatted tables (Tables 1-5)
- All 7 embedded 300 DPI main figures (Figures 1-7)
- Complete formatted References (27 cited published/preprint works with DOIs)
- Zero modification to .venv when invoked via `uv run --with python-docx`.
"""

from __future__ import annotations

import base64
import html
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MS_DIR = PROJECT_ROOT / "manuscript"
FIG_DIR = MS_DIR / "figures"
HTML_OUT = MS_DIR / "_manuscript_print.html"
PDF_OUT = MS_DIR / "MedIA_Triad_Reliability_AI_Manuscript_Final.pdf"
DOCX_OUT = MS_DIR / "MedIA_Triad_Reliability_AI_Manuscript_Final.docx"

TITLE = (
    "Mask-Free Motion-Guided Localization Rescues Cross-Hospital Generalization of "
    "Frozen 3D MRI Foundation Models: A Locked Multi-Vendor and Reliability Audit"
)
AUTHOR_LIST = [
    ("Sara Sweidan", "a,*", "Assoc. Prof. of Artificial Intelligence", "Sweidan_ds@fci.bu.edu.eg"),
    ("Hossam Fakher", "a", "", "Hossam.fakher@fci.bu.edu.eg"),
    ("Maha Otman", "a", "", ""),
    ("Abdelaziz Faramawy", "a", "", ""),
    ("Kareem A. Salama", "a,*", "", "Kareemayman@fci.bu.edu.eg"),
]
AFFILIATION = "a Artificial Intelligence Department, Faculty of Computers and Artificial Intelligence, Benha University, Benha, Egypt"
CORRESPONDENCE = "* Corresponding authors: Assoc. Prof. Sara Sweidan (Sweidan_ds@fci.bu.edu.eg); Kareem A. Salama (Kareemayman@fci.bu.edu.eg). Co-author email: Hossam Fakher (Hossam.fakher@fci.bu.edu.eg)."
REPO_URL = "https://github.com/Kareem-Ayman-salama/Triad-Reliability-AI"

HIGHLIGHTS = [
    "Locked external audit of frozen Triad vs. UKB cardiac FM CineMA on 470 CMR patients.",
    "Confounded DEV favored static 160 mm crops, which collapsed externally on ACDC.",
    "Mask-free 4D motion ROI + SpatialStd reached 0.667 BAcc and 0.907 AUROC on ACDC.",
    "Generalist frozen Triad (0 CMR pretrain) beat frozen CineMA by +26.7 pp on ACDC.",
    "Softmax OOD failed universally; hospital shift saturated feature OOD thresholds.",
]

KEYWORDS = "3D MRI foundation models; Cardiac MRI; Domain shift; Mask-free localization; Calibration; Out-of-distribution detection"

ABSTRACT_PARTS = [
    (
        "Background and Objective:",
        "Three-dimensional magnetic resonance imaging (3D MRI) foundation models such as Triad promise parameter-efficient transfer across organs and scanners, yet their cross-hospital reliability under realistic mask-free deployment, site-label confounding, unseen scanner vendors, and unmodeled pathologies remains poorly characterized. We conducted a cryptographically locked external validation study to audit frozen Triad representations in multi-center cine cardiac MRI (CMR) cardiomyopathy classification and benchmark them against the domain-specific UK Biobank cardiac foundation model CineMA.",
    ),
    (
        "Methods:",
        "Across 470 patients (940 end-diastolic/end-systolic volumes) from M&Ms and ACDC, we froze five strict patient-level partitions: seen-vendor development (DEV_SEEN_POOL, n=155), seen-vendor internal test (TEST_SEEN, n=49), unseen scanner vendors (TEST_UNSEEN_VENDOR, n=54, GE/Canon), independent external hospital (EXT_ACDC_CORE, n=90), and authentic novel pathologies (OOD_NOVEL_PATH, n=122). Twelve models were locked under Protocol v3.1 prior to held-out inference, combining confirmatory hypothesis testing (phase-aware adapter P01 vs. capacity-matched MLP B05), acquisition-shortcut controls (metadata-only and header-geometry-only classifiers), and a controlled preprocessing/pooling ablation separating coarse 256 mm global average pooling (C01), static centered 160 mm cropping (A2/A4/A6), high-resolution 96³ cropping (C02), and mask-free 4D cine motion-guided cardiac localization with spatial standard deviation pooling (C04/C05b). In a pre-registered follow-up extension, we audited mechanistic cardiac off-centering, limited-label scarcity (10%–100%), exploratory feature-space out-of-distribution (OOD) detectors, and frozen CineMA (89.5M parameters, 74,916 UK Biobank CMR studies, 0% M&Ms/ACDC overlap) under identical mask-free preprocessing and validation-only temperature scaling (R01).",
    ),
    (
        "Results:",
        "The confirmatory adapter hypothesis (P01 vs. B05 on coarse C01) was falsified across all held-out cohorts (Holm-adjusted McNemar p ≥ 0.277), with both collapsing to chance on external ACDC (balanced accuracy [BAcc] 0.2333–0.3111). Severe site-label confounding in M&Ms development data (Cramér's V = 0.5173) caused metadata-only (0.5397 DEV → 0.3333 ACDC) and header-geometry-only (0.5718 → 0.2222) models to collapse externally, while inducing a complete development-to-external ranking reversal: static centered 160 mm cropping (A6) outperformed motion-guided ROI on confounded DEV (0.6516 vs. 0.5817) but collapsed on EXT_ACDC_CORE (0.4111), whereas mask-free motion-guided ROI + SpatialStd (C05b) rose to 0.6667 BAcc (95% CI [0.5778, 0.7556], macro-AUROC 0.8589, NLL 0.8274; ΔBAcc = +0.2556 vs. A6, McNemar p = 0.000191; +0.3556 vs. C01, p = 1.4 × 10⁻⁵), and C04 achieved 0.9067 macro-AUROC. Strikingly, despite zero cardiac pretraining and 4.8× fewer parameters, frozen generalist Triad C05b outperformed frozen UK Biobank CineMA on EXT_ACDC_CORE by +26.67 percentage points BAcc (0.6667 vs. 0.4000, Holm McNemar p = 0.000171, Holm Wilcoxon NLL p = 0.00792) because CineMA suffered severe DCM prior collapse (77/90 predicted DCM) despite retaining 0.7893 AUROC. Under limited labels, static A6 and C01 exhibited shortcut-amplifying negative external scaling (50% → 100% labels degraded ACDC BAcc from 0.4852 to 0.4000), whereas C05b scaled monotonically (0.4408 at 10% → 0.6667 at 100%). Mechanistically, unseen Vendor D exhibited 40.85 mm mean cardiac off-centering (63.0% > 30 mm across unseen vendors vs. 17.4% DEV), explaining net rescues (+23/90 ACDC, +6/54 unseen vendor). Finally, softmax OOD detection failed universally across both Triad and CineMA (M&Ms AUROC 0.42–0.52; ACDC 0.53–0.63); exploratory PCA subspace residual and Cosine k-NN improved in-domain M&Ms OOD by +15–27 pp (CineMA 0.7166, Triad C04 0.6399), but DEV-fitted operating thresholds saturated at 92%–100% rejection under external hospital covariate shift.",
    ),
    (
        "Conclusions:",
        "Representation localization and spatial-dispersion pooling—not heavier downstream adapters or domain-matched pretraining alone—govern cross-hospital generalization of frozen 3D MRI foundation models under site-confounded development data. Nevertheless, persistent unseen-vendor miscalibration (ECE 0.24–0.33) and covariate-shift saturation of OOD thresholds preclude unmonitored clinical deployment without target-site calibration and dedicated anomaly safeguards.",
    ),
]

TABLES = {
    "T1": {
        "caption": "Table 1. Frozen patient-level cohort partitions (N = 470 eligible patients; 940 ED/ES volumes) and acquisition characteristics.",
        "headers": ["Partition", "Dataset", "Scanners / Centers", "N", "Pathology Composition", "Role"],
        "rows": [
            ["DEV_SEEN_POOL", "M&Ms", "Vendors A, B (Centers 1–3)", "155", "42 NOR, 60 DCM, 53 HCM", "4-fold DEV training & R01 fit"],
            ["TEST_SEEN", "M&Ms", "Vendors A, B (Centers 1–3)", "49", "12 NOR, 28 DCM, 9 HCM", "Locked internal seen-vendor"],
            ["TEST_UNSEEN_VENDOR", "M&Ms", "Vendors C, D (Centers 4, 5)", "54", "25 NOR, 9 DCM, 20 HCM", "Locked unseen-vendor shift"],
            ["EXT_ACDC_CORE", "ACDC", "Siemens (Dijon Hosp.)", "90", "30 NOR, 30 DCM, 30 HCM", "Locked external hospital"],
            ["OOD_NOVEL_PATH", "M&Ms + ACDC", "Multi-vendor + Dijon", "122", "62 M&Ms OOD + 60 ACDC OOD", "Novel-pathology OOD rejection"],
        ],
    },
    "T2": {
        "caption": "Table 2. Locked Phase 10 external validation across all 12 serialized models (DEV-only R01 temperature scaling; bold highlights best external imaging performance).",
        "headers": ["Locked Model", "DEV BAcc", "TEST_SEEN BAcc", "TEST_SEEN AUROC", "UNSEEN_V BAcc", "UNSEEN_V AUROC", "EXT_ACDC BAcc [95% CI]", "EXT_ACDC AUROC", "EXT_ACDC NLL", "ΔBAcc (ACDC−DEV)"],
        "rows": [
            ["C05b_ROI_GAP_STD (Motion)", "0.5817", "0.6521", "0.8236", "0.5600", "0.7540", "0.6667 [0.578, 0.756]", "0.8589", "0.8274", "+0.0850"],
            ["C04_ROI_STD (Motion)", "0.6091", "0.6085", "0.8071", "0.5000", "0.7460", "0.5667 [0.489, 0.644]", "0.9067", "0.8487", "−0.0424"],
            ["A2_160mm_Mid_GAP (Static)", "0.6762", "0.5212", "0.7576", "0.4733", "0.7259", "0.4778 [0.389, 0.567]", "0.7054", "1.0497", "−0.1984"],
            ["C02_96_GAP_STD (Static 96³)", "0.6242", "0.4854", "0.7830", "0.5067", "0.7186", "0.4444 [0.356, 0.533]", "0.6969", "1.0158", "−0.1798"],
            ["A4_160mm_Mid_STD (Static)", "0.6312", "0.5463", "0.7819", "0.5067", "0.7723", "0.4111 [0.333, 0.489]", "0.7870", "1.0967", "−0.2201"],
            ["A6_160mm_Mid_GAP_STD (Static)", "0.6516", "0.4788", "0.7721", "0.4767", "0.7453", "0.4111 [0.333, 0.489]", "0.7635", "1.1059", "−0.2405"],
            ["B05_Phase8_12ckpts (C01 MLP)", "0.5382", "0.6177", "0.8091", "0.4900", "0.7432", "0.3111 [0.222, 0.400]", "0.5200", "1.1900", "−0.2271"],
            ["C01_GAP_4464 (L2 LogReg)", "0.5279", "0.5899", "0.8252", "0.4767", "0.7003", "0.3111 [0.222, 0.400]", "0.5452", "1.1306", "−0.2168"],
            ["CL_Ridge_C01_4464", "0.5500", "0.6667", "0.8239", "0.4767", "0.7077", "0.2889 [0.200, 0.378]", "0.5219", "1.1448", "−0.2611"],
            ["P01_Phase9_12ckpts (C01 Adapter)", "0.4999", "0.5860", "0.8017", "0.4933", "0.7201", "0.2333 [0.156, 0.311]", "0.4941", "1.2189", "−0.2666"],
            ["Metadata_Only_M05 (Shortcut)", "0.5397", "0.5278", "0.8903", "0.3333", "0.5000", "0.3333 [0.333, 0.333]", "0.5000", "1.1038", "−0.2064"],
            ["Header_Geometry_Only (Shortcut)", "0.5718", "0.4444", "0.7042", "0.3900", "0.6115", "0.2222 [0.144, 0.300]", "0.5339", "1.1753", "−0.3496"],
        ],
    },
    "T3": {
        "caption": "Table 3. Head-to-head comparison of frozen generalist Triad (0 CMR pretraining, 18.6M params) vs. frozen domain-specific CineMA (74,916 UKB CMR studies, 89.5M params) under identical mask-free motion ROI, 4-fold DEV linear probing, and R01 calibration.",
        "headers": ["Backbone (Pretraining)", "Probe Pool", "DEV BAcc", "TEST_SEEN BAcc", "TEST_SEEN AUROC", "UNSEEN_V BAcc (ECE)", "EXT_ACDC BAcc [95% CI]", "EXT_ACDC AUROC (ECE)"],
        "rows": [
            ["Triad-SwinB (0 CMR, 18.6M)", "C05b (GAP+STD)", "0.5817", "0.6521", "0.8236", "0.5600 (0.2892)", "0.6667 [0.578, 0.756]", "0.8589 (0.1619)"],
            ["Triad-SwinB (0 CMR, 18.6M)", "C04 (STD)", "0.6091", "0.6085", "0.8071", "0.5000 (0.2658)", "0.5667 [0.489, 0.644]", "0.9067 (0.1546)"],
            ["CineMA ConvViT (75k UKB, 89.5M)", "Motion GAP", "0.6099", "0.7011", "0.8235", "0.5367 (0.1488)", "0.4556 [0.389, 0.522]", "0.7741 (0.2224)"],
            ["CineMA ConvViT (75k UKB, 89.5M)", "Motion CLS+GAP", "0.6431", "0.6151", "0.8299", "0.5467 (0.1409)", "0.4778 [0.389, 0.567]", "0.7585 (0.1134)"],
            ["CineMA ConvViT (75k UKB, 89.5M)", "Motion GAP+STD", "0.6764", "0.6601", "0.8618", "0.6033 (0.2414)", "0.4000 [0.344, 0.456]", "0.7893 (0.2706)"],
        ],
    },
    "T4": {
        "caption": "Table 4. Limited-label scarcity curve (E04): mean R01-calibrated Balanced Accuracy on independent external EXT_ACDC_CORE (n = 90) across 3 stratified sub-draws × 4 frozen DEV folds.",
        "headers": ["Representation", "10% (~12)", "25% (~29)", "50% (~58)", "100% (~116)", "External Scaling Regime"],
        "rows": [
            ["Triad C01_GAP (Coarse 256 mm)", "0.3444", "0.3259", "0.3259", "0.3000", "Negative scaling (shortcut overfitting)"],
            ["Triad A6_Mid160_GAP_STD (Static)", "0.3815", "0.4703", "0.4852", "0.4000", "Negative scaling (50% → 100%: −8.5 pp)"],
            ["CineMA Motion192_GAP_STD (UKB)", "0.3297", "0.3889", "0.3630", "0.4000", "Stalled / DCM-prior collapsed"],
            ["Triad C04_ROI_STD (Motion)", "0.3926", "0.4296", "0.6222", "0.5778", "Strong positive scaling"],
            ["Triad C05b_ROI_GAP_STD (Motion)", "0.4408", "0.4741", "0.6111", "0.6667", "Monotonic positive scaling"],
        ],
    },
    "T5": {
        "caption": "Table 5. Matched-domain novel-pathology OOD detection: locked Softmax Entropy (R01) vs. post-Phase-10 exploratory DEV-fitted feature-space detectors (R02; 10,000 stratified bootstrap 95% CIs).",
        "headers": ["Representation", "OOD Method", "M&Ms AUROC [95% CI]", "M&Ms FPR95", "ACDC AUROC [95% CI]", "ACDC FPR95 (DEV-q80 Rej)"],
        "rows": [
            ["Triad C04_ROI_STD", "Softmax Entropy", "0.4852 [0.376, 0.595]", "0.918", "0.5517 [0.459, 0.643]", "0.789 (N/A)"],
            ["Triad C04_ROI_STD", "Cosine k-NN (k=10)", "0.6399 [0.533, 0.740]", "0.837", "0.4339 [0.344, 0.529]", "0.967 (1.000)"],
            ["Triad C05b_ROI_GAP_STD", "Softmax Entropy", "0.4427 [0.333, 0.551]", "0.918", "0.5974 [0.508, 0.689]", "0.789 (N/A)"],
            ["Triad C05b_ROI_GAP_STD", "PCA Subspace Residual", "0.6165 [0.507, 0.719]", "0.878", "0.4385 [0.348, 0.531]", "0.922 (1.000)"],
            ["CineMA Motion_GAP_STD", "Softmax Entropy", "0.4427 (point est.)", "0.939", "0.5452 (point est.)", "0.911 (N/A)"],
            ["CineMA Motion_GAP_STD", "Mahalanobis (Class-Cond.)", "0.5918 [0.481, 0.695]", "0.918", "0.6326 [0.540, 0.720]", "0.833 (0.950)"],
            ["CineMA Motion_GAP_STD", "PCA Subspace Residual", "0.7166 [0.609, 0.815]", "0.735", "0.6789 [0.591, 0.763]", "0.756 (1.000)"],
        ],
    },
}

FIGURES = {
    "F1": (
        FIG_DIR / "fig1_methodology_block_diagram.png",
        "Fig. 1. End-to-end methodological architecture and locked external validation pipeline (Protocol v3.1 + Phase 10.5). Raw uncropped 4D cine MRI volumes undergo mask-free 4D motion-guided localization prior to dual-phase feature extraction through frozen generalist Triad-SwinB-SimMIM (18.64M params, 0 CMR pretraining) and frozen domain-specific CineMA (89.49M params, 74,916 UKB CMR studies), with all probes, R01 calibration, and exploratory R02 OOD detectors fitted strictly on DEV_SEEN_POOL.",
    ),
    "F2": (
        FIG_DIR / "fig2_qualitative_cmr_roi_examples.png",
        "Fig. 2. Qualitative de-identified mid-ventricular short-axis CMR examples from three patients rescued by mask-free motion-guided C05b over static centered A6 (Row A: M&Ms unseen Vendor D HCM; Row B: external ACDC HCM; Row C: external ACDC NOR). Columns show: (1) raw ED slice with static 160 mm (red dashed) vs. motion-guided 160 mm (green solid) bounding boxes and centroid shift vector; (2) mask-free 4D cine motion energy heatmap M(x, y, z) highlighting the beating myocardium without GT masks; (3) static 160 mm 64×64 input showing off-center/clipped myocardium; and (4) motion-guided 160 mm 64×64 input centering the ventricles.",
    ),
    "F3": (
        FIG_DIR / "fig1_study_design.png",
        "Fig. 3. Frozen multi-center cohort design (N = 470 patients; 940 ED/ES volumes) illustrating strict patient-level separation across seen-vendor development, internal seen-vendor test, unseen scanner vendors (GE/Canon), independent external hospital (ACDC), and novel-pathology OOD cohorts, alongside severe site-label confounding in M&Ms development centers (Cramér's V = 0.5173).",
    ),
    "F4": (
        FIG_DIR / "fig2_dev_to_external_reversal.png",
        "Fig. 4. Complete development-to-external ranking reversal across locked Phase 10 models: static 160 mm crops and shortcut controls dominate confounded DEV_SEEN_POOL but collapse on EXT_ACDC_CORE, whereas mask-free motion-guided C05b and C04 generalize across hospitals.",
    ),
    "F5": (
        FIG_DIR / "fig3_roi_mechanics_and_rescue.png",
        "Fig. 5. Mechanistic ROI localization audit across all 470 patients. (A) Physical displacement between mask-free 4D cine cardiac centroid and static volume center peaks sharply on unseen vendors (34.6 mm mean; 63% > 30 mm). (B) Per-patient classification rescues (+) vs. harms (−) achieved by C05b over static A6 and coarse C01.",
    ),
    "F6": (
        FIG_DIR / "fig4_triad_vs_cinema_j01.png",
        "Fig. 6. Frozen generalist Triad vs. frozen domain-specific UK Biobank CineMA (J01) across held-out cohorts: (A) Balanced Accuracy with 95% stratified bootstrap CIs and (B) Macro-AUROC. Triad C05b significantly outperforms CineMA on external ACDC (+26.67 pp BAcc, Holm McNemar p = 0.000171) due to CineMA's cross-hospital DCM prior collapse.",
    ),
    "F7": (
        FIG_DIR / "fig5_e04_limited_label_curves.png",
        "Fig. 7. Limited-label scarcity curves (E04, 10%–100% of DEV training folds, 3 sub-draws × 4 folds, shaded ±1 SD). On EXT_ACDC_CORE (D), static A6 and coarse C01 degrade as confounded labels increase, whereas motion-localized C05b scales monotonically.",
    ),
    "F8": (
        FIG_DIR / "fig6_unseen_vendor_shift_and_domain_dist.png",
        "Fig. 8. Unseen-vendor error mechanics and domain-shift magnitude. (A) Excess DCM prediction rate on unseen Vendor C (0% true DCM) and Vendor D (23.7% true DCM). (B) Representation centroid RMS z-shift relative to DEV_SEEN_POOL showing 38% shift reduction via motion-guided C04.",
    ),
    "F9": (
        FIG_DIR / "fig7_feature_space_ood_dissociation.png",
        "Fig. 9. Exploratory post-Phase-10 OOD dissociation (R02) across Triad and CineMA. (A) In-domain M&Ms near-OOD rises +15–27 pp with Cosine k-NN and PCA Subspace Residual over Softmax Entropy. (B) Under external ACDC hospital shift, Triad feature-space distances collapse while CineMA PCA Residual retains 0.679 AUROC yet suffers 100% DEV-q80 threshold saturation.",
    ),
}

SECTIONS = [
    ("h1", "1. Introduction"),
    ("p", "Self-supervised three-dimensional magnetic resonance imaging (3D MRI) foundation models have recently emerged as general-purpose volumetric backbones for segmentation, registration, and diagnostic classification (Wang et al., 2026; Yang et al., 2026; Qiu et al., 2026; Rajendran et al., 2026). In particular, Triad (Wang et al., 2026) demonstrated that a 3D hierarchical Swin Transformer pretrained via masked image modeling on 129,302 brain, breast, and prostate volumes (Triad-129K) transfers effectively to diverse downstream tasks. Concurrently, domain-specialized foundation models such as CineMA (Fu et al., 2026), pretrained on 74,916 UK Biobank cine cardiac MRI (CMR) studies, achieved strong downstream cardiac performance under full end-to-end fine-tuning."),
    ("p", "Despite rapid progress, four methodological gaps limit clinical translation of frozen 3D MRI foundation models in resource-constrained hospital settings: (1) Oracle mask dependency: public cardiac benchmarks frequently crop images around ground-truth (GT) left-ventricular segmentation masks during preprocessing (Fu et al., 2026), leaking manual localization unavailable at blind clinical inference; (2) Hidden site-label and acquisition-geometry shortcuts: multi-center cohorts often exhibit strong associations between clinical site, scanner vendor, field-of-view (FOV) geometry, and pathology prevalence (Campello et al., 2021; Godau et al., 2025; Mahmutoglu et al., 2025), meaning internal cross-validation cannot separate genuine anatomical features from framing shortcuts; (3) Unverified parameter-efficient adaptation: lightweight adapters are widely proposed for low-label regimes (Wu et al., 2025; Perramon Llussà et al., 2026), yet few studies lock their architectures prior to external hospital testing; and (4) Safety under unseen vendors and unmodeled diseases: prior CMR foundation-model evaluations omit probability calibration (ECE, NLL), risk-coverage selective prediction, and authentic novel-pathology OOD rejection (Fu et al., 2026; Lechuga López et al., 2026)."),
    ("p", "To address these gaps rigorously, we conducted a cryptographically locked, CPU-reproducible external validation study of frozen Triad-SwinB-SimMIM across 470 multi-center CMR patients from M&Ms (Campello et al., 2021) and ACDC (Bernard et al., 2018), complemented by a pre-registered domain-specific reference comparison against frozen UK Biobank CineMA (Fu et al., 2026). Rather than reporting only favorable model iterations, we preserve the full scientific arc: (i) honest falsification of our initial phase-aware adapter (P01) against a capacity-matched MLP (B05); (ii) quantification of site, geometry, and upstream public-dataset duplicate confounders; (iii) discovery and mechanistic proof of a complete development-to-external ranking reversal favoring mask-free 4D cine motion-guided cardiac localization and spatial standard deviation pooling (SpatialStd); (iv) a striking cross-hospital reversal in which generalist frozen Triad outperforms domain-specific frozen CineMA on external ACDC due to vendor-prior collapse; and (v) sobering negative safety findings on softmax and representation-space OOD detection under simultaneous hospital shift."),

    ("h1", "2. Related Work"),
    ("h2", "2.1 Generalist vs. Domain-Specific 3D MRI Foundation Models"),
    ("p", "Recent 3D MRI foundation models span organ-agnostic volumetric encoders such as Triad (Wang et al., 2026), Decipher-MR (Yang et al., 2026), multi-sequence pretraining frameworks (Qiu et al., 2026), and enhancement-driven backbones (Sun et al., 2025), alongside organ-specialized models including BrainIAC (Tak et al., 2026), SAT3D (Peiris et al., 2026), MCSeg (Ye et al., 2026), and CineMA (Fu et al., 2026). While CineMA reports 0.992 AUROC on ACDC after 800-epoch end-to-end fine-tuning with GT-LV cropping, its M&Ms multi-class F1 dropped to 39.84% in supplementary evaluation, and its frozen behavior under mask-free external shift and OOD pathologies has not been evaluated."),
    ("h2", "2.2 Domain Shift, Calibration, and Selective Safety in Medical AI"),
    ("p", "Multi-scanner MRI reliability studies demonstrate substantial cross-vendor representation drift (Mahmutoglu et al., 2025; Navarro González et al., 2026) and prevalence-driven miscalibration (Godau et al., 2025; Murugesan et al., 2025). Post-hoc temperature scaling (Guo et al., 2017) improves in-domain calibration without altering top-1 accuracy, while selective prediction (Geifman and El-Yaniv, 2017; Lechuga López et al., 2026) and OOD detectors—including softmax entropy, free energy (Liu et al., 2020), regularized Mahalanobis distance (Lee et al., 2018), and deep nearest neighbors (Sun et al., 2022)—are widely proposed for clinical safety. Our study directly evaluates these mechanisms together under real multi-vendor and external-hospital shifts using strictly frozen development parameters."),

    ("h1", "3. Materials and Methods"),
    ("h2", "3.1 Cohorts, Licensing, and Frozen Patient-Level Partitions"),
    ("p", "We utilized two retrospective, fully de-identified public short-axis cine CMR benchmarks under non-commercial research terms: M&Ms (Campello et al., 2021) and ACDC (Bernard et al., 2018; University Hospital of Dijon, CC BY-NC-SA 4.0). Raw uncropped 4D cine NIfTI volumes were acquired without using GT-cropped dataset mirrors or manual segmentation masks at any stage of feature extraction or inference. For ACDC, all 150 full 4D cine sequences were cryptographically verified byte-for-byte (150/150 exact uncompressed ED and ES voxel SHA-256 and spatial-zoom parity) against official CREATIS ED/ES frames."),
    ("p", "Three core cardiomyopathies shared across both cohorts defined the in-distribution (ID) classification task: Normal (NOR), Dilated Cardiomyopathy (DCM), and Hypertrophic Cardiomyopathy (HCM). All 470 eligible patients (940 ED/ES volumes; 3 M&Ms scans with missing pathology labels were excluded prior to locking) were assigned once to five immutable patient-disjoint partitions (manifest SHA-256 6651b514...8b9bc; Table 1, Fig. 1, and Fig. 3): DEV_SEEN_POOL (n = 155, 4 frozen folds of 39/39/39/38 patients), TEST_SEEN (n = 49), TEST_UNSEEN_VENDOR (n = 54, Vendor C/Center 4 [n = 16] and Vendor D/Center 5 [n = 38]), EXT_ACDC_CORE (n = 90, balanced 30/30/30), and OOD_NOVEL_PATH (n = 122: 62 M&Ms near-OOD [HHD, ARV, IHD, LVNC, Other] + 60 ACDC near-OOD [30 MINF, 30 RV])."),
    ("table", "T1"),
    ("fig", "F1"),
    ("fig", "F3"),
    ("p", "Pretraining Overlap and Upstream Voxel Duplicate Audit: Cardiac MRI is absent from the Triad-129K pretraining corpus (brain, breast, prostate only), though ACDC was used in Triad's downstream registration evaluation (Wang et al., 2026). CineMA was pretrained exclusively on UK Biobank (0% M&Ms/ACDC overlap; Fu et al., 2026). Label-blind SHA-256 auditing of all 940 uncompressed ED/ES voxel arrays uncovered zero duplicate patient IDs, zero identical ED/ES frames, and zero M&Ms–ACDC overlap, but identified four upstream public-dataset voxel duplicates: one M&Ms DEV-vs-TEST_UNSEEN_VENDOR pair, one M&Ms OOD-vs-TEST_UNSEEN_VENDOR ED pair, and two known within-partition ACDC pairs (one in EXT_ACDC_CORE, one in OOD_NOVEL_PATH). Per frozen protocol, zero patients were silently removed; all primary results were verified across deduplicated and strict-untouched sensitivity slices."),

    ("h2", "3.2 Mask-Free 4D Cine Motion-Guided Localization and Feature Extraction"),
    ("p", "All MRI preprocessing was strictly mask-free and deterministic using only voxel intensities and NIfTI headers. Raw volumes were reoriented to canonical RAS coordinates (for Triad) or native short-axis (X, Y, Z) with slice axis last (for CineMA). To localize the beating heart without manual annotations, we computed a combined 4D temporal motion energy map from the full cine sequence I(x, y, z, t):"),
    ("eq", "M(x, y, z) = 0.6 · clip(σ_t(I) / P_99(σ_t(I)), 0, 2) + 0.4 · clip(|I_ES − I_ED| / P_99(|I_ES − I_ED|), 0, 2)"),
    ("p", "This map was smoothed with an isotropic physical Gaussian kernel (σ = 12 mm) and weighted by a soft central anatomical Gaussian prior (σ_in-plane = 0.28 L, σ_through-plane = 0.40 L) to suppress peripheral respiratory chest-wall motion. The cardiac center c_mm was defined as the energy-weighted centroid of the top 5% voxels (with through-plane stabilization 0.7 c_mid,z + 0.3 c_z to preserve base-to-apex coverage, and automatic fallback to geometric center if ||c_mm − c_mid||_2 > 75 mm; triggered in only 1/470 patients, within OOD_NOVEL_PATH). Representative mid-ventricular slices illustrating the mask-free motion energy map and resulting cardiac ROI crops are presented in Fig. 2."),
    ("fig", "F2"),
    ("p", "Using the frozen Triad-SwinB-SimMIM encoder (18,637,362 parameters, 0 trainable; checkpoint SHA-256 d4dd7fcb...922), we extracted five hierarchical feature stages (48, 96, 192, 384, 768 channels; 1,488 channels per phase) independently for ED and ES volumes, forming paired vectors [f_ED, f_ES, f_ES − f_ED]. Four regimes were compared under identical locked cross-validation: (i) C01 (coarse static 256 mm FOV at 64³, GAP, 4,464-d); (ii) A2/A4/A6 (static centered 160 mm FOV at 64³ using GAP, SpatialStd, or GAP+SpatialStd [8,928-d]); (iii) C04/C05b (mask-free motion-guided 160 mm FOV at 64³, zero extra backbone FLOPs vs. C01, using SpatialStd [4,464-d] or GAP+SpatialStd [8,928-d]); and (iv) C02 (static centered 256 mm FOV at 96³, GAP+SpatialStd)."),

    ("h2", "3.3 Locked Models, Pre-Registered CineMA Reference, and Reliability Protocols"),
    ("p", "Locked Phase 10 Models (Protocol v3.1): Twelve models were serialized and SHA-256 locked prior to held-out execution: confirmatory coarse C01 pair—proposed phase-aware multi-scale gated adapter P01 (372,777 params; 4 folds × 3 seeds) vs. capacity-matched MLP B05 (373,011 params); linear/ridge C01 baselines (C01_GAP, CL_Ridge); shortcut controls (Metadata_Only_M05 and Header_Geometry_Only); and nested L2-regularized logistic regression probes (C ∈ {10⁻⁴, ..., 10} selected via 3-fold inner CV strictly inside each DEV training fold) for A2, A4, A6, C02, C04, and C05b. Validation-only scalar temperature scaling (R01; Guo et al., 2017) minimized inner-CV out-of-fold NLL strictly on DEV_SEEN_POOL. Held-out inference used the 4-fold calibrated ensemble with zero test-set refitting."),
    ("p", "Pre-Registered Domain-Specific Cardiac Reference (J01: Frozen CineMA): In Phase 10.5 (Protocol 10.5-v1.0), we evaluated the official UK Biobank-pretrained CineMA SAX ConvViT encoder (pretrained/cinema.safetensors, MIT license, 89,490,112 frozen parameters, SHA-256 a841b7e9...5590) across all 470 patients. Each volume was resampled to CineMA's native (1.0, 1.0, 10.0) mm spacing, cropped/padded to (192, 192, 16) around our exact mask-free 4D cine motion-guided center (zero GT masks), intensity-clipped to [0.95, 99.5] percentiles, and scaled to [0, 1]. We extracted 768-d CLS, patch GAP, and patch SpatialStd across [ED, ES, ES−ED] (GAP 2,304-d, CLS+GAP 4,608-d, GAP+STD 4,608-d) and trained the identical 4-fold DEV nested L2 logistic probe + R01 calibration."),
    ("p", "Limited-Label Scarcity (E04) and Exploratory Feature-Space OOD (R02): Nested probes and R01 temperatures were trained on stratified 10% (~12 pts/fold), 25% (~29), 50% (~58), and 100% (~116) subsets of each DEV training fold (3 deterministic sub-draws × 4 folds). As an explicitly labeled post-Phase-10 exploratory diagnostic (R02), we fitted three representation-space OOD scorers strictly on DEV_SEEN_POOL: class-conditional Ledoit–Wolf regularized Mahalanobis distance (Lee et al., 2018; Ledoit and Wolf, 2004) in the DEV 95%-variance PCA subspace, L2-normalized Cosine k-NN distance (k = 10; Sun et al., 2022), and orthogonal PCA subspace residual norm, calibrated via DEV out-of-fold 80th/95th percentile thresholds."),

    ("h2", "3.4 Statistical Analysis"),
    ("p", "Classification used balanced accuracy (BAcc), macro-F1, and one-vs-rest macro-AUROC; calibration used multiclass NLL, Brier score, and 15-bin ECE; selective prediction used AURC and frozen DEV q20 coverage/accuracy; OOD detection used AUROC and FPR95. All 95% confidence intervals used 10,000 stratified patient-level bootstrap resamples (seed 42). Paired binary correctness was tested via two-sided exact McNemar tests, paired patient-level NLL via Wilcoxon signed-rank tests, and multiplicity controlled via Holm–Bonferroni adjustment (Holm, 1979). All experiments executed deterministically on CPU FP32 (Windows, Python 3.12, PyTorch 2.15)."),

    ("h1", "4. Results"),
    ("h2", "4.1 Locked Phase 10 Confirmatory Falsification and DEV-to-External Reversal"),
    ("p", "Table 2 summarizes locked R01-calibrated performance across all 12 models. First, the confirmatory hypothesis (P01 vs. B05 on coarse C01) was falsified: P01 did not outperform B05 on any held-out cohort (TEST_SEEN 0.5860 vs. 0.6177; TEST_UNSEEN_VENDOR 0.4933 vs. 0.4900; EXT_ACDC_CORE 0.2333 vs. 0.3111; Holm McNemar p ≥ 0.277, Holm Wilcoxon NLL p ≥ 0.547), and both collapsed to chance on ACDC."),
    ("p", "Second, site-label and acquisition-geometry shortcuts heavily inflated development scores: Metadata_Only_M05 (0.5397 DEV) and Header_Geometry_Only (0.5718 DEV) both outperformed coarse image models on DEV_SEEN_POOL, yet collapsed to 0.3333 and 0.2222 BAcc on EXT_ACDC_CORE. Crucially, this confounding induced a complete development-to-external ranking reversal (Fig. 4): static centered 160 mm cropping (A2 0.6762, A6 0.6516, A4 0.6312) and 96³ centered (C02 0.6242) led on confounded DEV_SEEN_POOL, but dropped −18.0 to −24.1 pp on EXT_ACDC_CORE (0.4111–0.4778). Conversely, mask-free 4D cine motion-guided ROI + SpatialStd generalized strongly: C05b ranked #1 on EXT_ACDC_CORE (0.6667 BAcc, 95% CI [0.5778, 0.7556], +8.50 pp above DEV; macro-F1 0.6502; AUROC 0.8589; NLL 0.8274) and #1 on TEST_UNSEEN_VENDOR (0.5600 BAcc, AUROC 0.7540), while C04 (4,464-d) achieved the highest external macro-AUROC (0.9067, 95% CI [0.8635, 0.9437]) and lowest external AURC (0.2064). On EXT_ACDC_CORE, C05b significantly outperformed coarse C01 (ΔBAcc = +0.3556 [+0.2333, +0.4778], McNemar 43/11, p = 1.4 × 10⁻⁵) and static A6 (ΔBAcc = +0.2556 [+0.1556, +0.3556], McNemar 30/7, p = 0.000191, Wilcoxon NLL p = 0.00153). Rankings were fully invariant across deduplicated and strict-untouched slices."),
    ("table", "T2"),
    ("fig", "F4"),

    ("h2", "4.2 Mechanistic Proof of Motion-ROI Rescues and Unseen-Vendor Shift"),
    ("p", "Auditing per-patient motion-guided cardiac centroids across all 470 patients revealed a pronounced geometric shift on unseen scanners (Fig. 5): while DEV_SEEN_POOL averaged 20.66 mm off-centering (17.4% > 30 mm), TEST_UNSEEN_VENDOR jumped to 34.56 mm (median 36.40 mm, max 74.69 mm, 63.0% > 30 mm, Mann–Whitney p < 10⁻⁶), driven by Vendor D/Center 5 (n = 38, mean shift 40.85 mm, median in-plane zoom 0.7955 mm, slab thickness 130 mm). Consequently, C05b delivered +23 net rescued patients (30 rescued vs. 7 harmed) over static A6 and +32 (43 vs. 11) over coarse C01 on EXT_ACDC_CORE, plus +6 net rescues (7 vs. 1; rescued mean shift 30.33 mm vs. 14.92 mm harmed; +14.81 pp gain in high-shift scans) on TEST_UNSEEN_VENDOR. In representation space (Fig. 8B), motion-guided localization reduced centroid RMS z-shift from DEV by 38% on unseen vendors (C01 0.4651 → C04 0.2894) and 24% on external ACDC (0.8407 → 0.6375)."),
    ("fig", "F5"),

    ("h2", "4.3 Generalist Frozen Triad vs. Domain-Specific Frozen CineMA (J01)"),
    ("p", "Under identical mask-free 4D cine motion-guided localization and 4-fold DEV nested probing (Table 3 and Fig. 6), UK Biobank-pretrained CineMA (89.5M params) outperformed generalist Triad (18.6M params, 0 cardiac pretraining) on confounded M&Ms DEV_SEEN_POOL (0.6764 vs. 0.5817 BAcc; 0.8555 vs. 0.7798 AUROC) and was statistically indistinguishable on TEST_SEEN (Holm McNemar p = 1.0) and TEST_UNSEEN_VENDOR (0.6033 vs. 0.5600, p = 1.0)."),
    ("p", "However, on independent external EXT_ACDC_CORE (n = 90), frozen CineMA collapsed sharply: CineMA_motion192_GAP_STD fell to 0.4000 BAcc (95% CI [0.3444, 0.4556], ECE 0.2706, NLL 1.0822) and CineMA_CLS_GAP to 0.4778 BAcc (0.7585 AUROC). Generalist Triad C05b beat frozen CineMA_GAP_STD by +26.67 pp BAcc (95% CI [+16.67, +36.67] pp, 28 vs. 4 discordant patients, Holm McNemar p = 0.000171, Holm Wilcoxon NLL p = 0.00792) and beat CineMA_CLS_GAP by +18.89 pp (Holm p = 0.0185); Triad C04 also exceeded CineMA_GAP_STD by +16.67 pp BAcc and +11.74 pp macro-AUROC (0.9067 vs. 0.7893, Holm p = 0.0185, Wilcoxon NLL Holm p = 0.00362). Confusion-matrix inspection revealed the exact failure mode: although frozen CineMA retained 0.7893 ACDC ranking AUROC, it predicted 77/90 (85.6%) of balanced ACDC patients as DCM ([2 NOR, 77 DCM, 11 HCM]; CLS_GAP: 52/90 = 57.8% DCM), reflecting hypersensitivity of single-scanner UK Biobank features to M&Ms site-DCM confounding (Center_3 = 100% DCM)."),
    ("table", "T3"),
    ("fig", "F6"),

    ("h2", "4.4 Limited-Label Scarcity (E04): Shortcut-Amplifying Negative Scaling"),
    ("p", "Label-budget curves from 10% (~12 pts/fold) to 100% (~116 pts/fold) exposed a striking divergence on external ACDC (Table 4 and Fig. 7). Providing more confounded M&Ms labels improved A6 on DEV_SEEN_POOL (0.5308 at 50% → 0.6786 at 100%) yet degraded external ACDC accuracy from 0.4852 down to 0.4000 (negative external scaling); coarse C01 similarly declined from 0.3444 (10%) to 0.3000 (100%), and frozen CineMA remained prior-collapsed (≤ 0.4000) at every budget. In contrast, motion-localized Triad C05b scaled monotonically from 0.4408 (10%) to 0.6667 (100%)—achieving higher external ACDC accuracy with 10% of labels (~12 patients/fold) than A6, C01, or CineMA trained on 100% of labels."),
    ("table", "T4"),
    ("fig", "F7"),

    ("h2", "4.5 Calibration Shift, Selective Prediction, and Feature-Space OOD Dissociation"),
    ("p", "Unseen-Vendor Miscalibration: DEV-fitted R01 temperature scaling reduced NLL relative to uncalibrated logits on TEST_UNSEEN_VENDOR (e.g., A6 ΔNLL = −0.4879, p = 0.000395; C05b −0.1161, p = 0.0291), yet absolute miscalibration remained severe across both Triad (ECE 0.24–0.33) and CineMA (GAP+STD ECE 0.2414). Vendor decomposition (Fig. 8A) traced this to severe DCM prior over-prediction: Vendor C (Center 4, n = 16) contains zero true DCM patients (11 NOR, 5 HCM), yet C01 and A6 predicted DCM in 56.3%–68.8% of cases (C05b reduced this to 31.3%). Under frozen DEV q20 selective prediction, C05b achieved 67.4% coverage / 72.7% accuracy on TEST_SEEN and 65.6% coverage / 67.8% accuracy on EXT_ACDC_CORE, but dropped to 37%–40% on TEST_UNSEEN_VENDOR."),
    ("fig", "F8"),
    ("p", "Universal Softmax OOD Failure vs. Exploratory Feature-Space OOD (R02): Locked softmax OOD scoring (MSP, Entropy, Free Energy) failed across all 12 Triad models and all 3 CineMA variants (Table 5 and Fig. 9): M&Ms near-OOD AUROC hovered near chance (0.42–0.52, FPR95 0.89–0.98) and ACDC near-OOD remained weak (0.53–0.63, FPR95 0.77–0.92). In our post-Phase-10 exploratory feature-space diagnostic (R02), DEV-fitted PCA Subspace Residual and Cosine k-NN (k = 10) lifted in-domain M&Ms near-OOD by +15 to +27 pp over Softmax Entropy (Triad C04 Cosine k-NN: 0.6399, 95% CI [0.533, 0.740]; CineMA PCA Residual: 0.7166, [0.609, 0.815]), driven by ARV (0.695) and Other (0.722) while concentric mimics (HHD vs. HCM, 0.48–0.58) remained inseparable. Critically, under external ACDC hospital shift, Triad feature-space ranking collapsed (0.39–0.52) while CineMA PCA Residual reached 0.6789 [0.591, 0.763]; however, for both Triad and CineMA, DEV-fitted q80 operating thresholds saturated at 91.7%–100.0% rejection on ACDC because inter-hospital covariate shift pushed both ID and OOD external scans outside the DEV manifold."),
    ("table", "T5"),
    ("fig", "F9"),

    ("h1", "5. Discussion and Limitations"),
    ("p", "1. Preprocessing Localization Dominates Downstream Adapter Complexity: Adding a 373K-parameter phase-aware gated adapter (P01) over coarse 256 mm global average pooled features failed to outperform an ordinary MLP (B05) or linear probe (C01). Conversely, replacing coarse/static framing with a zero-parameter, mask-free 4D cine motion-guided 160 mm crop and spatial heterogeneity pooling (SpatialStd) improved external ACDC balanced accuracy by +35.6 pp and macro-AUROC to 0.9067 at identical encoder compute."),
    ("p", "2. Domain-Matched Pretraining Does Not Guarantee Frozen Cross-Hospital Robustness: Generalist frozen Triad (0 cardiac pretraining scans, 18.6M params) outperformed 75K-study cardiac CineMA (89.5M params) by +26.7 pp BAcc on external ACDC. Crucially, CineMA dominated M&Ms DEV (0.8555 AUROC), retained 0.7893 ACDC AUROC, and beat Triad in feature-space OOD ranking (0.7166/0.6789), yet single-scanner UK Biobank pretraining rendered frozen CineMA probes acutely sensitive to M&Ms site-prevalence shortcuts, shifting its decision boundary toward 85.6% DCM predictions on ACDC."),
    ("p", "3. Confounded Internal Cross-Validation Actively Misleads Model Selection: Our E04 negative-scaling discovery demonstrates that under strong site-pathology confounding (Cramér's V = 0.5173), larger development label budgets and stronger internal CV scores can anti-correlate with external hospital generalization. Reporting shortcut baselines (metadata-only and header-geometry-only) alongside label-blind voxel deduplication should become standard practice (Tejani et al., 2024; Collins et al., 2024)."),
    ("p", "4. Covariate Shift Swamps Semantic OOD Thresholds: While PCA subspace residual and Cosine k-NN substantially outperform softmax entropy for in-domain novel pathology detection, DEV-fitted operating quantiles saturate (92%–100% rejection) once deployed at an external hospital. Safe clinical deployment therefore requires disentangling covariate shift from semantic novelty rather than relying on fixed source-site thresholds."),
    ("h2", "5.1 Limitations"),
    ("p", "First, CineMA was evaluated as a frozen linear probe to match Triad's CPU-reproducible compute budget rather than multi-GPU 800-epoch full fine-tuning. Second, Phase 10.5 feature-space OOD (R02) is an explicitly demarcated post-Phase-10 exploratory diagnostic rather than a pre-Phase-10 confirmatory endpoint. Third, moderate held-out cohort sizes (n = 49, 54, 90) yield 95% CIs of ±8–15 pp, and certain M&Ms centers lack all three classes (marked UNDEFINED_MISSING_CLASS_SUPPORT). Fourth, direct CREATIS ACDC API access timed out during acquisition and was resolved via 150/150 byte-exact cryptographic verification of uncropped 4D volumes against official CREATIS frames. Fifth, remote GPU acceleration remains optional and unverified; all reported runtimes reflect reproducible CPU FP32 execution. Finally, this study is retrospective methodological research and explicitly demonstrates that current calibration and OOD performance do not support autonomous clinical deployment."),

    ("h1", "6. Conclusion"),
    ("p", "Through a cryptographically locked, mask-free external validation across 470 multi-center cardiac MRI patients, we demonstrated that simple 4D cine motion-guided cardiac localization combined with spatial standard deviation pooling transforms a frozen, organ-agnostic 3D MRI foundation model (Triad, 18.6M params, zero cardiac pretraining) from chance external accuracy (0.3111) to robust cross-hospital cardiomyopathy classification (0.6667 BAcc, 0.8589–0.9067 macro-AUROC on ACDC), outperforming static cropping, heavier phase-aware adapters, and even a frozen 75K-study cardiac foundation model (CineMA) under hospital shift. At the same time, persistent unseen-vendor miscalibration and hospital-shift saturation of OOD thresholds highlight essential reliability challenges that must be solved before clinical deployment."),

    ("h1", "CRediT Authorship Contribution Statement"),
    ("p", "Sara Sweidan: Supervision, Conceptualization, Methodology, Validation, Writing – review & editing. Hossam Fakher: Supervision, Methodology, Validation, Writing – review & editing. Maha Otman: Investigation, Data curation, Methodology, Writing – review & editing. Abdelaziz Faramawy: Formal analysis, Validation, Investigation, Writing – review & editing. Kareem A. Salama: Conceptualization, Software, Methodology, Formal analysis, Visualization, Writing – original draft."),
    ("h1", "Declarations and Ethics Statements"),
    ("p", "Declaration of Competing Interest: The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper."),
    ("p", f"Data, Code, and Ethics Statement: All MRI scans originate from publicly available, de-identified challenge benchmarks (M&Ms; ACDC) used strictly for non-commercial academic research. No raw MRI files, ground-truth segmentation masks, or private per-patient prediction tables are redistributed. Complete reproducible code, frozen protocol manifests, SHA-256 checksums, CLAIM 2024 / TRIPOD+AI checklists, and aggregate verification tables are publicly released at {REPO_URL}."),
    ("p", "Declaration of Generative AI and AI-Assisted Technologies in the Writing Process: During the preparation of this work, the authors used authorized AI-assisted software engineering and academic editing tools under full human supervision for data-pipeline automation, statistical verification scripting, figure generation, and manuscript formatting. After using these tools, the authors reviewed and verified all experimental outputs, cryptographic checksums, statistical tests, and scientific claims against executable code and immutable artifacts on disk, and take full responsibility for the content of the publication."),
]

REFERENCES = [
    "Bernard, O., Lalande, A., Zotti, C., Cervenansky, F., Yang, X., et al. (2018). Deep learning techniques for automatic MRI cardiac multi-structures segmentation and diagnosis: Is the problem solved? IEEE Transactions on Medical Imaging, 37(11), 2514–2525. https://doi.org/10.1109/tmi.2018.2837502",
    "Campello, V. M., Gkontra, P., Izquierdo, C., Martin-Isla, C., Sojoudi, A., et al. (2021). Multi-centre, multi-vendor and multi-disease cardiac segmentation: The M&Ms challenge. IEEE Transactions on Medical Imaging, 40(12), 3543–3554. https://doi.org/10.1109/tmi.2021.3090082",
    "Collins, G. S., Moons, K. G. M., Dhiman, P., Riley, R. D., Beam, A. L., et al. (2024). TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ, 385, e078378. https://doi.org/10.1136/bmj-2023-078378",
    "Fu, Y., Bai, W., Yi, W., Manisty, C., Bhuva, A. N., Treibel, T. A., Moon, J. C., Clarkson, M. J., Davies, R. H., & Hu, Y. (2026). Development and validation of a versatile foundation model for cine cardiac magnetic resonance image analysis. Communications Medicine, 6, 408. https://doi.org/10.1038/s43856-026-01636-0",
    "Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural networks. Advances in Neural Information Processing Systems (NeurIPS), 30.",
    "Godau, P., Kalinowski, P., Christodoulou, E., & Reinke, A. (2025). Navigating prevalence shifts in image analysis algorithm deployment. Medical Image Analysis, 103504. https://doi.org/10.1016/j.media.2025.103504",
    "Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. Proceedings of the 34th International Conference on Machine Learning (ICML), 70, 1321–1330.",
    "Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70.",
    "Lechuga López, L. J., Shamout, F. E., & Rudner, T. G. J. (2026). An empirical analysis of calibration and selective prediction in multimodal clinical condition classification. Proceedings of Machine Learning Research. https://doi.org/10.48550/arxiv.2603.02719",
    "Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. Journal of Multivariate Analysis, 88(2), 365–411. https://doi.org/10.1016/S0047-259X(03)00096-4",
    "Lee, K., Lee, K., Lee, H., & Shin, J. (2018). A simple unified framework for detecting out-of-distribution samples and adversarial attacks. Advances in Neural Information Processing Systems (NeurIPS), 31.",
    "Liu, W., Wang, X., Owens, J., & Li, Y. (2020). Energy-based out-of-distribution detection. Advances in Neural Information Processing Systems (NeurIPS), 33, 21464–21475.",
    "Mahmutoglu, M. A., Rastogi, A., Brugnara, G., Vollmuth, P., et al. (2025). Optimizing MRI sequence classification performance: insights from domain shift analysis. European Radiology, 35(11), 6710–6718. https://doi.org/10.1007/s00330-025-11671-5",
    "Murugesan, B., Vasudeva, S. A., Liu, B., & Lombaert, H. (2025). Neighbor-aware calibration of segmentation networks with penalty-based constraints. Medical Image Analysis, 103501. https://doi.org/10.1016/j.media.2025.103501",
    "Navarro González, R., Caballero-Lillo, P., Gallo, A., Aja-Fernández, S., Planchuelo-Gómez, Á., & de Luis-García, R. (2026). Cross-scanner reliability of brain MRI foundation models: A travelling-heads study. medRxiv preprint. https://doi.org/10.64898/2026.03.23.26348808",
    "Peiris, H., Wang, S., Egan, G. F., Harandi, M. T., Law, M., & Chen, Z. (2026). Segment any tumour: an uncertainty-aware vision foundation model for whole-body analysis. Nature Communications, 17(1), 9640. https://doi.org/10.1038/s41467-026-76531-2",
    "Perramon Llussà, J., Jiménez-Sánchez, A., Skorupko, G., Avgoustidis, F., Martín-Isla, C., Lekadir, K., & Gkontra, P. (2026). Med-DualLoRA: Local adaptation of foundation models for 3D cardiac MRI. arXiv preprint arXiv:2603.10967. https://doi.org/10.48550/arxiv.2603.10967",
    "Qiu, Z., Wang, X., Xie, Z., Zhou, J., Wang, Y., et al. (2026). Large-scale multi-sequence pretraining for generalizable MRI analysis in versatile clinical applications. Nature Biomedical Engineering. https://doi.org/10.1038/s41551-026-01740-5",
    "Rajendran, P., Safari, M., He, W., & Hu, M. (2026). Foundation models in medical image analysis: A systematic review and quantitative analysis. Medical Image Analysis, 104293. https://doi.org/10.1016/j.media.2026.104293",
    "Sun, Y., Ming, Y., Zhu, X., & Li, Y. (2022). Out-of-distribution detection with deep nearest neighbors. Proceedings of the 39th International Conference on Machine Learning (ICML), 162, 20827–20840.",
    "Sun, Y., Wang, L., Li, G., Lin, W., & Wang, L. (2025). A foundation model for enhancing magnetic resonance images and downstream segmentation, registration and diagnostic tasks. Nature Biomedical Engineering, 9(4), 521–538. https://doi.org/10.1038/s41551-024-01283-7",
    "Tak, D., Garomsa, B. A., Zapaishchykova, A., Chaunzwa, T. L., Pardo, J. C., et al. (2026). A generalizable foundation model for analysis of human brain MRI. Nature Neuroscience, 29(4), 945–956. https://doi.org/10.1038/s41593-026-02202-6",
    "Tejani, A. S., Klontzas, M. E., Gatti, A. A., Mongan, J. T., Moy, L., Park, S. H., & Kahn, C. E. (2024). Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. Radiology: Artificial Intelligence, 6(4), e240300. https://doi.org/10.1148/ryai.240300",
    "Wang, S., Safari, M., Li, Q., Chang, C.-W., Qiu, R. L. J., Roper, J., Yu, D. S., & Yang, X. (2026). Vision foundation model for 3D magnetic resonance imaging segmentation, classification, and registration. Medical Image Analysis, 110, 103992. https://doi.org/10.1016/j.media.2026.103992",
    "Wu, J., Wang, Z., Hong, M., Ji, W., Fu, H., Xu, Y., Xu, M., & Jin, Y. (2025). Medical SAM adapter: Adapting segment anything model for medical image segmentation. Medical Image Analysis, 102, 103547. https://doi.org/10.1016/j.media.2025.103547",
    "Yang, Z., D'Souza, N., Megyeri, I., Xu, X., Shandiz, A. H., et al. (2026). Decipher-MR: a vision-language foundation model for 3D MRI representations. npj Digital Medicine, 9(1), 419. https://doi.org/10.1038/s41746-026-02596-4",
    "Ye, Z., Zheng, H., & Zhang, T. (2026). MCSeg: Pre-training and fine-tuning volumetric pyramid transformer for multi-modal cardiac image segmentation. IEEE Journal of Biomedical and Health Informatics. https://doi.org/10.1109/jbhi.2026.3733783",
]


def _img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_html_and_pdf() -> None:
    authors_html = ", ".join(
        f"<strong>{html.escape(name)}</strong><sup>{html.escape(sup)}</sup>" for name, sup, _, _ in AUTHOR_LIST
    )
    parts = [
        """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Medical Image Analysis — Triad-Reliability-AI</title>
<style>
  @page {
    size: A4;
    margin: 16mm 14mm 17mm 14mm;
    @top-left { content: "S. Sweidan et al."; font-family: "Times New Roman", Georgia, serif; font-size: 8pt; font-style: italic; color: #555; }
    @top-right { content: "Medical Image Analysis (Elsevier Q1 Submission Template)"; font-family: "Times New Roman", Georgia, serif; font-size: 8pt; color: #555; }
    @bottom-center { content: counter(page); font-family: "Times New Roman", Georgia, serif; font-size: 8.5pt; color: #333; }
  }
  @page :first { @top-left { content: none; } @top-right { content: none; } }
  body {
    font-family: "Times New Roman", Georgia, serif;
    font-size: 9.4pt;
    line-height: 1.38;
    color: #111;
    margin: 0;
  }
  /* Classic Elsevier Medical Image Analysis Monochrome Header */
  .masthead {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-top: 1.5px solid #000000;
    border-bottom: 0.75px solid #000000;
    padding: 5px 0;
    margin-bottom: 12px;
    font-family: "Times New Roman", Georgia, serif;
  }
  .masthead-left { font-size: 12pt; font-weight: bold; color: #000000; }
  .masthead-sub { font-size: 7.8pt; color: #333333; font-style: italic; }
  .masthead-right { text-align: right; font-size: 8pt; color: #222222; }
  h1.title {
    font-family: "Times New Roman", Georgia, serif;
    font-size: 15.5pt;
    line-height: 1.22;
    color: #000000;
    margin: 0 0 8px 0;
    font-weight: bold;
  }
  .authors { font-size: 10.2pt; color: #000000; margin: 0 0 4px 0; }
  .affil { font-size: 8.5pt; color: #222222; margin: 0 0 2px 0; font-style: italic; }
  .corr { font-size: 8pt; color: #222222; margin: 0 0 3px 0; }
  .repo { font-size: 8pt; color: #000000; margin: 0 0 10px 0; font-family: "Times New Roman", Georgia, serif; }
  .repo a { color: #000000; text-decoration: underline; }
  /* Classic Elsevier Article Info + Abstract Grid (Pure Monochrome Rules) */
  .front-grid {
    display: grid;
    grid-template-columns: 26% 72%;
    gap: 2%;
    border-top: 1px solid #000000;
    border-bottom: 1px solid #000000;
    padding: 8px 0;
    margin-bottom: 10px;
  }
  .art-info { font-size: 8pt; line-height: 1.35; border-right: 0.6px solid #888888; padding-right: 8px; }
  .art-info h4 {
    font-family: "Times New Roman", Georgia, serif;
    font-size: 8pt;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    color: #000000;
    margin: 0 0 4px 0;
    border-bottom: 0.5px solid #888888;
    padding-bottom: 2px;
  }
  .art-info p { margin: 0 0 5.5px 0; }
  .abstract-col h4 {
    font-family: "Times New Roman", Georgia, serif;
    font-size: 8.5pt;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    color: #000000;
    margin: 0 0 4px 0;
  }
  .abstract-col p { margin: 0 0 4.5px 0; text-align: justify; font-size: 8.5pt; line-height: 1.35; }
  .hl-box {
    background: #F8F8F8;
    border-top: 0.75px solid #000000;
    border-bottom: 0.75px solid #000000;
    padding: 6px 10px;
    margin: 0 0 11px 0;
    page-break-inside: avoid;
  }
  .hl-title { font-family: "Times New Roman", Georgia, serif; font-size: 8.2pt; font-weight: bold; color: #000000; text-transform: uppercase; letter-spacing: 0.3px; margin-bottom: 3px; }
  .hl-box ul { margin: 0; padding-left: 16px; font-size: 8.3pt; }
  .hl-box li { margin-bottom: 1.5px; }
  /* Classic Two-Column Medical Image Analysis Body (Pure Black Serif Headings) */
  .two-col {
    column-count: 2;
    column-gap: 6.5mm;
    column-fill: balance;
  }
  h2.sec {
    font-family: "Times New Roman", Georgia, serif;
    font-size: 10.5pt;
    font-weight: bold;
    color: #000000;
    margin: 10px 0 4px 0;
    break-after: avoid;
  }
  h3.subsec {
    font-family: "Times New Roman", Georgia, serif;
    font-size: 9.5pt;
    font-weight: bold;
    font-style: italic;
    color: #000000;
    margin: 7px 0 3px 0;
    break-after: avoid;
  }
  p.body { margin: 0 0 5.5px 0; text-align: justify; hyphens: auto; }
  .equation {
    column-span: all;
    text-align: center;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-style: italic;
    font-size: 9.2pt;
    padding: 5px 8px;
    margin: 6px 0;
    break-inside: avoid;
  }
  .table-wrap {
    column-span: all;
    margin: 9px 0;
    break-inside: avoid;
  }
  .table-cap { font-size: 8.4pt; font-weight: bold; color: #000000; margin-bottom: 3.5px; text-align: left; }
  table { width: 100%; border-collapse: collapse; font-family: "Times New Roman", Georgia, serif; font-size: 7.6pt; }
  th {
    background: #F2F2F2;
    color: #000000;
    border-top: 1.2px solid #000000;
    border-bottom: 0.75px solid #000000;
    padding: 3.5px 3.5px;
    text-align: left;
    font-weight: bold;
  }
  td { border-bottom: 0.35px solid #CCCCCC; padding: 2.8px 3.5px; vertical-align: top; color: #000000; }
  tr:last-child td { border-bottom: 1.2px solid #000000; }
  figure {
    column-span: all;
    margin: 9px 0;
    text-align: center;
    break-inside: avoid;
  }
  figure img {
    max-width: 97%;
    max-height: 108mm;
    object-fit: contain;
  }
  figcaption {
    font-size: 8pt;
    color: #111111;
    text-align: justify;
    margin-top: 4px;
    line-height: 1.32;
  }
  .refs { font-size: 7.7pt; line-height: 1.32; }
  .refs p { margin: 0 0 3.5px 0; padding-left: 14px; text-indent: -14px; text-align: justify; }
</style>
</head>
<body>
<div class="masthead">
  <div>
    <div class="masthead-left">Medical Image Analysis</div>
    <div class="masthead-sub">Elsevier &mdash; Journal homepage: www.elsevier.com/locate/media</div>
  </div>
  <div class="masthead-right">
    <strong>Original Research Article</strong><br/>
    Manuscript Preprint (elsarticle Two-Column Layout)
  </div>
</div>
"""
    ]
    parts.append(f'<h1 class="title">{html.escape(TITLE)}</h1>')
    parts.append(f'<p class="authors">{authors_html}</p>')
    parts.append(f'<p class="affil"><sup>a</sup> {html.escape(AFFILIATION[2:])}</p>')
    parts.append(f'<p class="corr">{html.escape(CORRESPONDENCE)}</p>')
    parts.append(f'<p class="repo">Reproducible Code &amp; Locked Protocols: <a href="{REPO_URL}">{REPO_URL}</a></p>')

    # Elsevier Article Info + Abstract grid
    parts.append('<div class="front-grid"><div class="art-info">')
    parts.append("<h4>Article Info</h4>")
    parts.append("<p><strong>Target Journal:</strong><br/>Medical Image Analysis (Elsevier, Q1)</p>")
    parts.append("<p><strong>Study Type:</strong><br/>Locked Multi-Vendor External Validation</p>")
    parts.append("<p><strong>Cohort Size:</strong><br/>470 CMR Patients (940 ED/ES Volumes)</p>")
    parts.append(f"<p><strong>Keywords:</strong><br/>{html.escape(KEYWORDS)}</p>")
    parts.append('</div><div class="abstract-col"><h4>Abstract</h4>')
    for lbl, txt in ABSTRACT_PARTS:
        parts.append(f"<p><strong>{html.escape(lbl)}</strong> {html.escape(txt)}</p>")
    parts.append("</div></div>")

    # Highlights
    parts.append('<div class="hl-box"><div class="hl-title">Highlights (Medical Image Analysis Mandatory Summary)</div><ul>')
    for h in HIGHLIGHTS:
        parts.append(f"<li>{html.escape(h)}</li>")
    parts.append("</ul></div>")

    # Two-column body
    parts.append('<div class="two-col">')
    for kind, val in SECTIONS:
        if kind == "h1":
            parts.append(f'<h2 class="sec">{html.escape(val)}</h2>')
        elif kind == "h2":
            parts.append(f'<h3 class="subsec">{html.escape(val)}</h3>')
        elif kind == "p":
            parts.append(f'<p class="body">{html.escape(val)}</p>')
        elif kind == "eq":
            parts.append(f'<div class="equation">{html.escape(val)} &nbsp;&nbsp; (1)</div>')
        elif kind == "table":
            tb = TABLES[val]
            parts.append(f'<div class="table-wrap"><div class="table-cap">{html.escape(tb["caption"])}</div><table><thead><tr>')
            for h in tb["headers"]:
                parts.append(f"<th>{html.escape(h)}</th>")
            parts.append("</tr></thead><tbody>")
            for r in tb["rows"]:
                bold_row = "C05b" in r[0] or "C04_ROI" in r[0] or (val == "T5" and "PCA Subspace Residual" in r[1] and "CineMA" in r[0])
                parts.append("<tr>")
                for cell in r:
                    c_esc = html.escape(cell)
                    parts.append(f"<td>{'<strong>' + c_esc + '</strong>' if bold_row else c_esc}</td>")
                parts.append("</tr>")
            parts.append("</tbody></table></div>")
        elif kind == "fig":
            fpath, cap = FIGURES[val]
            uri = _img_data_uri(fpath)
            parts.append(f'<figure><img src="{uri}" alt="{val}"/><figcaption>{html.escape(cap)}</figcaption></figure>')

    # References inside 2-column layout (standard MedIA style)
    parts.append('<h2 class="sec">References</h2><div class="refs">')
    for ref in REFERENCES:
        parts.append(f"<p>{html.escape(ref)}</p>")
    parts.append("</div></div></body></html>")

    HTML_OUT.write_text("\n".join(parts), encoding="utf-8")

    import tempfile
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if not chrome.is_file():
        chrome = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

    pdf_target = PDF_OUT.resolve()
    try:
        if pdf_target.exists():
            pdf_target.unlink()
    except PermissionError:
        pdf_target = (MS_DIR / "MedIA_Triad_Reliability_AI_Manuscript_v2.pdf").resolve()

    with tempfile.TemporaryDirectory() as tmp_profile:
        cmd = [
            str(chrome),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--user-data-dir={tmp_profile}",
            f"--print-to-pdf={pdf_target}",
            "--print-to-pdf-no-header",
            HTML_OUT.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if res.returncode != 0 or not pdf_target.is_file():
            raise RuntimeError(f"Headless PDF render failed: rc={res.returncode} stderr={res.stderr}")
    HTML_OUT.unlink(missing_ok=True)
    print(f"PDF CREATED: {pdf_target} ({pdf_target.stat().st_size:,} B)")


def _set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def build_docx() -> None:
    doc = Document()

    # Page margins (0.85 inch)
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)
        sec.different_first_page_header_footer = True
        hdr = sec.header.paragraphs[0]
        hdr.text = "Triad-Reliability-AI — Manuscript Preprint (Medical Image Analysis Format)"
        hdr.runs[0].font.name = "Times New Roman"
        hdr.runs[0].font.size = Pt(8.5)
        hdr.runs[0].font.color.rgb = RGBColor(0x66, 0x66, 0x66)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15

    # Banner (pure monochrome journal header)
    p_ban = doc.add_paragraph()
    r_ban = p_ban.add_run("Medical Image Analysis (Elsevier) — Original Research Article")
    r_ban.italic = True
    r_ban.font.name = "Times New Roman"
    r_ban.font.size = Pt(9.5)
    r_ban.font.color.rgb = RGBColor(0x22, 0x22, 0x22)

    # Title
    p_t = doc.add_paragraph()
    r_t = p_t.add_run(TITLE)
    r_t.bold = True
    r_t.font.name = "Times New Roman"
    r_t.font.size = Pt(15.5)
    r_t.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    # Authors in exact order with superscripts
    p_a = doc.add_paragraph()
    p_a.paragraph_format.space_after = Pt(3)
    for idx, (name, sup, _, _) in enumerate(AUTHOR_LIST):
        if idx > 0:
            p_a.add_run(", ")
        rn = p_a.add_run(name)
        rn.bold = True
        rn.font.size = Pt(11.5)
        rs = p_a.add_run(sup)
        rs.font.superscript = True
        rs.font.size = Pt(9)

    p_af = doc.add_paragraph()
    p_af.paragraph_format.space_after = Pt(2)
    raf = p_af.add_run(AFFILIATION)
    raf.italic = True
    raf.font.size = Pt(9.8)
    raf.font.color.rgb = RGBColor(0x11, 0x11, 0x11)

    p_cr = doc.add_paragraph()
    p_cr.paragraph_format.space_after = Pt(2)
    rcr = p_cr.add_run(CORRESPONDENCE)
    rcr.font.size = Pt(9.2)
    rcr.font.color.rgb = RGBColor(0x11, 0x11, 0x11)

    p_rep = doc.add_paragraph()
    p_rep.paragraph_format.space_after = Pt(10)
    rr = p_rep.add_run(f"Code & Locked Protocols: {REPO_URL}")
    rr.font.name = "Times New Roman"
    rr.font.size = Pt(9.2)
    rr.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    # Highlights neutral light-gray box (pure monochrome)
    hl_tbl = doc.add_table(rows=1, cols=1)
    _set_table_borders(hl_tbl)
    hl_cell = hl_tbl.cell(0, 0)
    _set_cell_bg(hl_cell, "F5F5F5")
    p0 = hl_cell.paragraphs[0]
    rh = p0.add_run("Highlights")
    rh.bold = True
    rh.font.name = "Times New Roman"
    rh.font.size = Pt(10)
    rh.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    for h in HIGHLIGHTS:
        ph = hl_cell.add_paragraph(f"•  {h}")
        ph.paragraph_format.space_after = Pt(2)
        for run in ph.runs:
            run.font.size = Pt(9.5)
            run.font.name = "Times New Roman"

    # Abstract
    p_ah = doc.add_paragraph()
    p_ah.paragraph_format.space_before = Pt(10)
    p_ah.paragraph_format.space_after = Pt(4)
    rah = p_ah.add_run("Abstract")
    rah.bold = True
    rah.font.name = "Times New Roman"
    rah.font.size = Pt(12)
    rah.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    for lbl, txt in ABSTRACT_PARTS:
        pa = doc.add_paragraph()
        pa.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pa.paragraph_format.space_after = Pt(4)
        rl = pa.add_run(lbl + " ")
        rl.bold = True
        rl.font.size = Pt(10)
        rt = pa.add_run(txt)
        rt.font.size = Pt(10)

    pk = doc.add_paragraph()
    pk.paragraph_format.space_after = Pt(10)
    rkl = pk.add_run("Keywords: ")
    rkl.bold = True
    rkl.font.size = Pt(10)
    rkt = pk.add_run(KEYWORDS)
    rkt.italic = True
    rkt.font.size = Pt(10)

    # Body sections (pure classic black Times New Roman headings)
    for kind, val in SECTIONS:
        if kind == "h1":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(val)
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(12.5)
            r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
        elif kind == "h2":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(val)
            r.bold = True
            r.italic = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)
            r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
        elif kind == "p":
            p = doc.add_paragraph(val)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif kind == "eq":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(val + "     (1)")
            r.italic = True
            r.font.size = Pt(10.5)
        elif kind == "table":
            tb = TABLES[val]
            pc = doc.add_paragraph()
            pc.paragraph_format.space_before = Pt(8)
            pc.paragraph_format.space_after = Pt(3)
            pc.paragraph_format.keep_with_next = True
            rc = pc.add_run(tb["caption"])
            rc.bold = True
            rc.font.size = Pt(9.5)

            t = doc.add_table(rows=1 + len(tb["rows"]), cols=len(tb["headers"]))
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            _set_table_borders(t)
            for j, h in enumerate(tb["headers"]):
                c = t.cell(0, j)
                _set_cell_bg(c, "F2F2F2")
                cp = c.paragraphs[0]
                cp.paragraph_format.space_after = Pt(2)
                cr = cp.add_run(h)
                cr.bold = True
                cr.font.name = "Times New Roman"
                cr.font.size = Pt(8.2)
                cr.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
            for i, row in enumerate(tb["rows"], start=1):
                bold_row = "C05b" in row[0] or "C04_ROI" in row[0] or (val == "T5" and "PCA Subspace Residual" in row[1] and "CineMA" in row[0])
                for j, val_cell in enumerate(row):
                    c = t.cell(i, j)
                    cp = c.paragraphs[0]
                    cp.paragraph_format.space_after = Pt(1.5)
                    cr = cp.add_run(val_cell)
                    cr.bold = bold_row
                    cr.font.name = "Times New Roman"
                    cr.font.size = Pt(8)
                    cr.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
            doc.add_paragraph().paragraph_format.space_after = Pt(4)
        elif kind == "fig":
            fpath, cap = FIGURES[val]
            pf = doc.add_paragraph()
            pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pf.paragraph_format.space_before = Pt(8)
            pf.paragraph_format.space_after = Pt(3)
            pf.paragraph_format.keep_with_next = True
            pf.add_run().add_picture(str(fpath), width=Inches(6.4))

            pcap = doc.add_paragraph()
            pcap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            pcap.paragraph_format.space_after = Pt(8)
            rcap = pcap.add_run(cap)
            rcap.font.size = Pt(9)
            rcap.font.name = "Times New Roman"
            rcap.font.color.rgb = RGBColor(0x11, 0x11, 0x11)

    # References
    prh = doc.add_paragraph()
    prh.paragraph_format.space_before = Pt(12)
    prh.paragraph_format.space_after = Pt(4)
    prh.paragraph_format.keep_with_next = True
    rrh = prh.add_run("References")
    rrh.bold = True
    rrh.font.name = "Times New Roman"
    rrh.font.size = Pt(12.5)
    rrh.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    for ref in REFERENCES:
        pr = doc.add_paragraph(ref)
        pr.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pr.paragraph_format.left_indent = Inches(0.25)
        pr.paragraph_format.first_line_indent = Inches(-0.25)
        pr.paragraph_format.space_after = Pt(3)
        for run in pr.runs:
            run.font.size = Pt(9.2)

    doc.save(str(DOCX_OUT))
    print(f"DOCX CREATED: {DOCX_OUT} ({DOCX_OUT.stat().st_size:,} B)")


def main() -> None:
    build_html_and_pdf()
    build_docx()


if __name__ == "__main__":
    main()
