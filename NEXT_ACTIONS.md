# Next Actions Checklist

**Updated:** 2026-12-25 (**Phase 10.5 Q1 STRENGTHENING COMPLETED AND VERIFIED — `PASS` | `READY FOR PHASE 11 Q1 MANUSCRIPT DRAFTING`**; Locked Phase 10 v3.1 untouched; Kaggle GPU optional & **UNVERIFIED**)  
*Complete Phase 10 evidence: [reports/PHASE_10_EXTERNAL_VALIDATION.md](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/reports/PHASE_10_EXTERNAL_VALIDATION.md). Phase 10.5 Q1 extension evidence: [reports/PHASE_10_5_Q1_STRENGTHENING.md](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/reports/PHASE_10_5_Q1_STRENGTHENING.md).*

---

## Completed — Phase 10 (Locked Protocol `v3.1`, `315` Held-Out Patients)

1. **Step 1 (Pre-Execution Audit):** Verified all `v3.1` artifact/model/cache/manifest SHA-256 hashes, reconstructed 12 `B05` DEV inner-CV `R01` temperatures (`0.0` BAcc parity diff), audited ACDC duplicates label-blindly, and recorded [pre_execution_verification_v3_1.json](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_10/pre_execution_verification_v3_1.json).
2. **Step 2 (Acquisition & Verification):** Acquired all `315/315` held-out 4D cine MRI volumes (`11.36 GiB`, `0` GT masks), verified `150/150` byte-exact ACDC 4D vs CREATIS ED/ES voxel parity, and identified upstream M&Ms/ACDC voxel duplicates pre-outcome.
3. **Step 3 (Locked Feature Extraction):** Extracted and merged all `16` verified `(partition, representation)` archives (`c01_64_256`, `mid160_64_160`, `motion160_64_160`, `c02_96_256`) + header geometry (`reload_max_abs_diff = 0.0`, `0` NaN/Inf).
4. **Steps 4–8 (Locked Inference, Classification, Calibration, OOD & Stats):** Saved atomic predictions pre-metrics and computed all 12 locked CSV/JSON deliverables under `results/phase_10/` (`10,000` stratified bootstrap resamples, exact McNemar for binary correctness, Wilcoxon for NLL, Holm–Bonferroni strictly within confirmatory family `P01 vs B05`).
5. **Steps 9–10 (Figures, Notebook, Tests & Review Package):** Generated `12` publication figures (300 DPI PNG + SVG), executed [Team17_Triad_Phase_10.ipynb](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/notebooks/Team17_Triad_Phase_10.ipynb), passed Phase 10 behavioral tests, and packaged privacy-verified `Team17_Phase_10_Review.zip`.

---

## Completed — Phase 10.5 (Q1 Strengthening & Diagnostic Extension)

1. **WP1 (Mechanistic Audit):** Quantified cardiac off-centering across all `470` patients (`TEST_UNSEEN_VENDOR` mean `34.56 mm`, Vendor D `40.85 mm`, `63.0% > 30 mm`), per-patient rescues (`+23/90` ACDC, `+6/54` unseen vendor), unseen-vendor `DCM` prior collapse, and `38%` representation shift reduction.
2. **WP2 (Exploratory Feature-Space OOD `R02`):** Demonstrated `+15–27 pp` in-domain M&Ms OOD gain for `PCA Subspace Residual` / `Cosine k-NN` over Softmax Entropy across both Triad (`0.640`) and `CineMA` (`0.717`), while proving DEV `q80` operating thresholds saturate (`92–100%`) under ACDC hospital covariate shift.
3. **WP3 (Limited-Label Scarcity Curve `E04`):** Discovered **shortcut-amplifying negative external scaling** for static `A6` (`50%→100%` drops ACDC `0.485→0.400`) and `C01` (`0.344→0.300`), contrasted with monotonic positive external scaling for `C05b` (`0.441→0.667`, beating 100%-labeled `A6`/`C01`/`CineMA` using only `10%` labels).
4. **WP4 (Domain-Specific Cardiac FM Reference `J01` — Frozen `CineMA`):** Extracted all `470` patients (`940` volumes) via official UKB-pretrained `CineMA` (`89.5M` params, MIT, `0%` overlap); proved frozen generalist Triad `C05b` (`0` CMR pretraining, `18.6M`) outperformed frozen `CineMA` by **`+26.67 pp` BAcc** (`0.6667 vs 0.4000`, Holm McNemar `p=0.000171`, Holm Wilcoxon NLL `p=0.00792`) on external ACDC due to `CineMA`'s `DCM` prior collapse (`77/90 = 85.6%` predicted DCM).
5. **Figures, Tests & Review ZIP:** Generated `5` × 300 DPI PNG + SVG figures (`figures/phase_10_5/`), passed `15/15` tests (`test_phase10_5_q1_strengthening.py` + `test_phase10_locked_v3_1.py`), and verified privacy-audited `Team17_Phase_10_5_Review.zip`.

---

## Completed — Phase 11 (Q1 Manuscript, Checklists & Clean GitHub Repository)

1. Drafted complete *Medical Image Analysis* Elsevier `elsarticle` LaTeX manuscript ([manuscript/main.tex](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/main.tex), [manuscript/references.bib](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/references.bib)), Markdown reading copy ([MANUSCRIPT_FULL.md](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/MANUSCRIPT_FULL.md)), and [SUPPLEMENTARY_MATERIAL.md](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/SUPPLEMENTARY_MATERIAL.md), with 7 curated main + 5 supplementary 300 DPI PNG/SVG figures.
2. Completed [CLAIM_2024_Checklist.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/CLAIM_2024_Checklist.csv), [TRIPOD_AI_Checklist.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/TRIPOD_AI_Checklist.csv), and [COVER_LETTER_MEDIA.md](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/manuscript/COVER_LETTER_MEDIA.md).
3. Prepared spotless, privacy-audited public Git repository on `main` (`README.md`, `LICENSE`, `CITATION.cff`, hardened `.gitignore`, `GITHUB_RELEASE_GUIDE.md`; `0` raw MRI/GT/checkpoints/secrets tracked) and Overleaf/Elsevier-ready `Team17_Phase_11_Submission_Package.zip`.

---

## Remaining User Actions (5 Minutes Before Journal Submission)

1. Push the clean `main` branch to GitHub via [GITHUB_RELEASE_GUIDE.md](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/GITHUB_RELEASE_GUIDE.md) (`gh auth login` + `gh repo create ... --push`).
2. Replace `<USERNAME>` and placeholder author affiliation/email in `manuscript/main.tex`, `manuscript/COVER_LETTER_MEDIA.md`, and `CITATION.cff`, compile `manuscript/main.tex` on Overleaf, and submit to *Medical Image Analysis* (Elsevier Editorial Manager).
