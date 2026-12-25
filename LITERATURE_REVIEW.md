# Literature Review (2025–2026 Priority)

## 1. Scope and Search Protocol

We conducted a structured verification-backed literature review using OpenAlex, CrossRef, and PubMed Central, prioritizing peer-reviewed articles published in 2025–2026 across *Medical Image Analysis*, *IEEE Transactions on Medical Imaging*, *IEEE Journal of Biomedical and Health Informatics*, *Nature* family journals, *Computers in Biology and Medicine*, *Scientific Reports*, *Pattern Recognition*, *European Radiology*, and *MICCAI/PMLR* proceedings, while explicitly labeling non-peer-reviewed preprints (`arXiv`, `medRxiv`). All 24 matrix entries in [RELATED_WORK_MATRIX.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/RELATED_WORK_MATRIX.csv) and 32 BibTeX records in [VERIFIED_REFERENCES.bib](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/VERIFIED_REFERENCES.bib) have verified titles, years, venues, and DOIs.

## 2. MRI-Specific and 3D Medical Vision Foundation Models

General 3D medical foundation models such as **VoCo** (`wu2025voco_tpami`, *IEEE TPAMI* 2025) and **RadFM** (`wu2025radfm`, *Nature Communications* 2025) established large-scale 3D self-supervised and multimodal pretraining, but relied heavily on CT volumes (`PreCT-160K`). **Triad** (`wang2026triad`, *Medical Image Analysis* 2026) directly targeted this CT-to-MRI domain gap by pretraining `PlainConvUNet` and `Swin-B` on **Triad-129K** (129,302 3D MRI volumes across brain, breast, and prostate) using SimMIM reconstruction regularized by frozen `Qwen3-Embedding-8B` imaging-parameter distributions.

Following Triad, 2026 saw rapid growth in MRI foundation models:
- **Multi-anatomy & Vision-Language MRI FMs:** **Decipher-MR** (`yang2026deciphermr`, *npj Digital Medicine* 2026) trained on 200K MRI series with radiology reports and highlighted modular frozen-encoder adaptation with lightweight decoders; **Qiu et al.** (`qiu2026multisequence`, *Nature Biomedical Engineering* 2026) investigated large-scale multi-sequence MRI pretraining; **MRI-CORE** (`dong2025mricore_preprint`, non-peer-reviewed arXiv 2025) analyzed anatomical similarity between pretraining and downstream MRI targets across 18 body regions.
- **Brain-Specific MRI FMs:** **BrainSegFounder** (`10.1016/j.media.2024.103301`, *MedIA* 2024), **BrainIAC** (`tak2026brainiac`, *Nature Neuroscience* 2026), **BrainFound** (`mazher2026brainfound`, *npj Imaging* 2026), **BrainDINO** (`wu2026braindino_preprint`, arXiv 2026), and **FOMO25** (`munk2026fomo25_preprint`, arXiv 2026) demonstrated strong label efficiency under few-shot brain MRI settings—notably finding in FOMO25 that compact pretrained 3D models often match or outperform oversized backbones under clinical domain shift.
- **Uncertainty-Aware Volumetric FMs:** **SAT3D** (`peiris2026sat3d`, *Nature Communications* 2026) integrated critic-guided uncertainty maps into a shifted-window 3D transformer for tumor segmentation, while **MCSeg** (`ye2026mcseg`, *IEEE JBHI* 2026) adapted volumetric pyramid transformers for cardiac segmentation.

**Synthesis:** While MRI foundation models improve average downstream accuracy, nearly all published evaluations focus on full fine-tuning, segmentation, or brain-specific tasks, leaving **frozen/PEFT classification transfer of multi-organ 3D MRI FMs (such as Triad) to out-of-organ multi-vendor MRI cohorts** underexplored.

## 3. Parameter-Efficient Adaptation & Frozen Foundation Models

Full fine-tuning of 3D foundation models under scarce labels causes overfitting and high compute/memory cost. **Med-SA** (`wu2025medsa`, *MedIA* 2025) demonstrated that adapting ~2% of parameters outperforms full fine-tuning across 17 medical tasks. In classification, **Lee et al.** (`lee2025pathology_bench`, *Computers in Biology and Medicine* 2025) systematically benchmarked linear probing vs. PEFT vs. full fine-tuning, showing PEFT closes the frozen-vs-fine-tuned performance gap while retaining out-of-distribution (OOD) stability.

In 3D MRI specifically:
- **Mouheb et al.** (`mouheb2025federated_sammed3d`, *MICCAI DeCaF* 2025) adapted frozen `SAM-Med3D` for dementia MRI classification.
- **Chen et al.** (`chen2026fewshot_preprint`, arXiv 2026) paired frozen 3D MRI backbones with task-specific LoRA adapters (<0.1% parameters) for few-shot continual learning.
- **Med-DualLoRA** (`perramon2026medduallora_preprint`, arXiv 2026) evaluated LoRA adaptation on a cine 3D cardiac MRI FM across **ACDC and M&Ms** vendor shifts (achieving 0.768 balanced accuracy).
- **ASSFT** (`yang2026assft`, *Pattern Recognition* 2026) combined domain-knowledge divergence and predictive uncertainty for label-efficient volumetric VFM adaptation.

Crucially, **Navarro González et al.** (`navarro2026travellingheads_preprint`, medRxiv 2026) proved via a travelling-heads MRI study that **full fine-tuning can severely degrade cross-scanner embedding reliability (`dbICC`) compared to regularized frozen-embedding probing**, establishing a direct theoretical and empirical rationale for keeping the foundation encoder frozen while adapting only constrained, geometry-preserving modules.

## 4. Calibration, Uncertainty, Selective Prediction, and Domain Shift

In high-stakes clinical diagnosis, point accuracy alone is insufficient:
- **Calibration & Prevalence/Domain Shifts:** **Murugesan et al.** (`murugesan2025calibration`, *MedIA* 2025) and **Godau et al.** (`godau2025prevalence`, *MedIA* 2025) showed that deep medical models suffer miscalibration under anatomical and prevalence shifts, requiring explicit calibration regularization. **Mahmutoglu et al.** (`mahmutoglu2025domain_shift`, *European Radiology* 2025) quantified accuracy degradation across cross-cohort MRI domain shifts.
- **Selective Prediction & Rejection:** **Aperstein et al.** (`aperstein2026selective_cxr`, *Scientific Reports* 2026) introduced quantile-calibrated entropy abstention for multi-pathology chest X-ray classification under cross-site shift, demonstrating 25–36% relative balanced-error reductions at 0.70 coverage with bootstrap CIs. **Luo et al.** (`luo2025retinal_uq_al`, *IEEE JBHI* 2025) and **Wang et al.** (`wang2025uavlfm`, *IEEE JBHI* 2025) applied uncertainty-aware FMs to 2D ocular diagnostics.
- **The Calibration–Abstention Failure Mode:** Crucially, **Lechuga López, Shamout, and Rudner** (`lechugalopez2026calibration_selective`, *PMLR* 2026) and **Mehrtens et al.** (`mehrtens2023pitfalls_conformal`, *MICCAI UNSURE* 2023) proved that **naive softmax confidence or uncalibrated uncertainty frequently fails in clinical selective prediction**, degrading performance under class imbalance and distribution shifts because models assign spuriously high confidence to misclassified shifted or minority-class samples.

## 5. Summary of Literature Convergence

No existing peer-reviewed study addresses **how to adapt a frozen 3D MRI foundation model (Triad) under limited labels so that both discriminative accuracy AND reliability (probability calibration, cross-vendor generalization, and OOD/novel-pathology selective abstention) are jointly preserved** without destabilizing the pretrained feature geometry.
