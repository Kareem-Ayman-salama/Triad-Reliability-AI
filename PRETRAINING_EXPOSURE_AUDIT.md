# Pretraining Exposure & Overlap Audit (Corrected & Qualified)

**Audit Date:** 2026-12-06  
**Supersedes:** Prior unqualified claim `"CONFIRMED INDEPENDENT — 0% overlap"` in [PRETRAINING_OVERLAP_AUDIT.md](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/PRETRAINING_OVERLAP_AUDIT.md) (preserved untouched per review boundary).

---

## 1. Why the Prior `"0% Overlap"` Claim Required Correction

An independent audit of **Triad** (*Wang et al., Medical Image Analysis 110:103992, 2026*, `PMC13195526`) and **Phase 4 artifacts** revealed three reasons why stating `"CONFIRMED INDEPENDENT — 0% overlap"` is scientifically over-strong and partially inaccurate:

1. **ACDC Was Explicitly Used for Out-of-Domain Evaluation in Triad (2026):** In `PMC13195526` **Table 1** (`"Out of domain | ACDC | Heart | MRI | 150 | 150"`) and **Section 4.3.1**, Triad's authors evaluated their pretrained backbones (`SwinUNETR`, `nnUNet`, etc.) on all **150 ACDC patients** for pairwise 3D cardiac registration. Although pretraining weights were **not** trained on ACDC, ACDC cannot be called completely unexposed to the Triad publication/method development loop.
2. **Pretraining Cohort Manifest Granularity & `34` vs `36` Discrepancy:** Triad-129K publishes **34** dataset names in **Table A.2** (spanning brain `50,022`, breast `46,116`, and prostate `33,164` series; Appendix A text cites `"36 datasets"`), **not** an exhaustive series-by-series patient ID list. Dataset-name audit confirms zero cardiac cohorts are listed, but mathematical proof of 0% patient overlap cannot be established without Triad-129K's private series manifest.
3. **Phase 4 Exploratory Smoke-Test Exposure:** Phase 4 (`scripts/smoke_test_phase4.py`) extracted frozen `Triad-SwinB-SimMIM` embeddings and computed 4-fold CV on **24 M&Ms patients** (`14 train`, `9 val`, and **`1 test` patient `B0L3Y2`**) and loaded **`13` ACDC `train` patients**.

---

## 2. Five-Axis Exposure Separation Matrix

| Cohort & Role | 1. Foundation Model Pretraining Exposure (`Triad-129K` vs `CineMA`) | 2. Triad Paper Downstream Training Exposure | 3. Triad Paper Downstream Evaluation Exposure | 4. Project-Level Model-Selection / Smoke Exposure | 5. Unknown / Unverifiable Overlap |
|---|---|---|---|---|---|
| **Triad-SwinB-SimMIM on M&Ms (`N=345` OpenDataset; `256`/`258` Core + `61`/`62` Near-OOD)** | **Likely Unexposed (By Published Cohort List):** Cardiac MRI is absent from Table A.2 (`0/34` listed cohorts; brain, breast, prostate only). | **None Documented:** M&Ms does not appear in Triad Table 1, Table 5, or Appendix A. | **None Documented:** M&Ms does not appear anywhere in Triad (*MedIA* 2026). | **Partial Exploratory Exposure (`24/320`):** `14` `train`, `9` `val`, and **`1` `test` (`B0L3Y2`)** were run through frozen `Triad-SwinB-SimMIM` for Phase 4 4-fold CV sanity check (`0.625` BAcc), though no `RPM-Adapter` hyperparameters were tuned. Remainder (`296/320` incl. 88/89 test, 41/42 unseen GE/Canon test) untouched. | Unreleased patient-level manifest of Triad-129K (`34` vs `36` Appendix discrepancy); de-identified alphanumeric UB IDs cannot be cross-hashed against non-cardiac repositories. |
| **Triad-SwinB-SimMIM on ACDC (`N=150`; `90` Core + `60` MINF/RV OOD)** | **Likely Unexposed (By Published Cohort List):** Cardiac MRI is absent from Table A.2 (`0/34` listed cohorts); Dijon University Hospital absent from Table A.2. | **No Pretraining Weight Contamination:** Official Epoch-100 `.pth` checkpoints precede all downstream fine-tuning; ACDC was not used in classification/segmentation training. | **YES — Evaluated in Triad Sec. 4.3.1 & Table 1:** All `150` ACDC patients were used for out-of-domain **3D image registration** benchmarking in Wang et al. (2026), informing Triad's architectural design/paper claims. | **Sample Check Exposure (`13/150`):** `13` ACDC `train` patients were downloaded and NIfTI-header verified in Phase 3 (`0` classification training or CV tuning performed on ACDC). All `50` ACDC `test` patients untouched. | Cannot independently rule out undocumented inclusion without Triad-129K full series list; cross-cohort independence vs M&Ms supported by disjoint countries (`France` vs `Spain/Germany/Canada`) and scanner pools. |
| **CineMA Reference (`mathpluscode/CineMA`, *Commun. Med.* 2026)** *(Comparative Audit)* | **100% Cardiac-Domain Pretrained (Non-M&Ms/ACDC Patient Overlap Unverified vs UKB):** Pretrained on **`74,916` UK Biobank CMR studies** (`15M` images, `48–70+` yrs, Siemens Aera UK). M&Ms/ACDC hospitals (Spain/Germany/Canada/France) are geographically distinct from UK Biobank. | **Fine-Tuned on M&Ms & ACDC:** Released CineMA CVD checkpoints (`mnms_sax`, `acdc_sax`) were fine-tuned end-to-end (800 epochs) on ACDC `90/10/50` & M&Ms `150/33/134`. | **Evaluated on M&Ms & ACDC:** Full downstream benchmarks reported in *Commun. Med.* 2026 Tables 3–8. | Not run locally or on Kaggle in this project (`0` exposure). | UKB vs M&Ms/ACDC patient overlap negligible geographically, **except** both `Rescan` & `Landmark` include UK cohorts and `CineMA` preprocessing directly leaks GT LV localization masks. |

---

## 3. Approved Qualified Language for All Manuscripts and Reports

All downstream reports and manuscript drafts MUST replace *"Confirmed Independent — 0% overlap"* with the following precise qualification:

> **Qualified Independence Statement:** *"Cross-referencing the 34 pretraining cohorts enumerated in Table A.2 of Wang et al. (Medical Image Analysis, 2026) indicates that Triad-129K comprises exclusively brain, breast, and prostate MRI repositories, with no documented cardiac MRI cohort. M&Ms has no documented pretraining or downstream exposure in Triad (2026). While ACDC (150 patients) is likewise absent from Triad-129K's listed pretraining sources, Wang et al. (2026, Table 1 & Section 4.3.1) evaluated ACDC as an out-of-domain registration benchmark; thus ACDC is treated as an independent classification/pathology cohort with prior registration-evaluation exposure in the Triad literature rather than claiming unverified 0% end-to-end ecosystem independence. Because Triad-129K's complete patient-series manifest is not publicly released (and Appendix A cites 36 datasets alongside Table A.2's 34), pretraining non-overlap is verified at the published dataset-inventory level."*
