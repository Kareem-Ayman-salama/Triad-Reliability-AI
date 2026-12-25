# Original Limitations & Gaps in Triad (2026)

Based on direct reading of the published *Medical Image Analysis* (2026) manuscript (`PMC13195526`) and audit of `third_party/Triad`:

1. **Severe Performance Drop Under Frozen-Encoder Adaptation (Sec. 4.2.3 & Fig. 9):**
   - When Triad's pretrained `Swin-B` encoder is kept frozen (`-LP`, linear probing), classification accuracy drops markedly compared to full fine-tuning (`-F`) — e.g., from **95.15%** down to **86.36%** (**-8.79%**) on ADNI.
   - Under frozen probing on out-of-domain datasets (`OrganMNIST3D`, `LLD-MMRI`), Triad does not consistently outperform CT-pretrained `VoCo-LP`. Yet full fine-tuning of 3D backbones is memory-intensive on consumer/Kaggle T4 GPUs and risks overfitting when labeled data are scarce.
   - Triad explores only the two extremes (**frozen linear probe** vs. **unconstrained full fine-tuning**), omitting parameter-efficient adaptation (adapters, multi-scale feature gating, LoRA).

2. **Multi-Scale Feature Neglect in Classification vs. `QuickStart.py`:**
   - Paper Sec. 2.2.2 pools only the **last-layer** encoder representation (`768-d` in Swin-B, `320-d` in PlainConvUNet), discarding fine-grained early-stage structural/boundary features even though `QuickStart.py` implements `forward_encs` concatenating all hierarchical stages (`1488-d` / `1120-d`).

3. **Zero Reliability, Calibration, or Selective Prediction (Abstention) Evaluation:**
   - Downstream classification relies solely on **raw Accuracy** (Table 5), ROC plots (Fig. 7), and confusion matrices (Fig. 8).
   - **Absent:** Probability calibration metrics (ECE, Brier score, NLL), post-hoc/learnable calibration under distribution shift, predictive uncertainty estimation, and risk–coverage / selective abstention analysis for clinical safety.

4. **Vulnerability to Class Imbalance & Unbalanced Metrics (Sec. 4.2.2, Fig. 8, Sec. 5):**
   - The authors explicitly note that Triad struggles on minority classes in imbalanced datasets (e.g., OrganMNIST3D categories 1–4) and acknowledge that pretraining alone cannot resolve class imbalance—yet report only overall Accuracy rather than Balanced Accuracy or Macro-F1.

5. **No Systematic Limited-Label or Cross-Cohort / Scanner-Shift Classification Benchmark:**
   - All classification experiments train on 100% of each dataset's training split; label-efficiency curves (10%, 25%, 50%, 100%) are absent.
   - Scanner/vendor/site stratification is explicitly listed by the authors as an unaddressed limitation (Sec. 5: *"a fully controlled analysis of scanner- or protocol-specific generalization remains challenging"*).

6. **Organ Scope Restriction (3 Organs Only):**
   - Triad-129K spans **brain, breast, and prostate** only; generalization to other clinically vital 3D MRI domains (e.g., cardiac cine MRI) remains untested for classification (ACDC was tested only for registration).

7. **Textual Supervision Scope & Missing Downstream Code:**
   - Pretraining text consists solely of DICOM Series Descriptions (no pathology/diagnostic semantics), and the public repository omits all downstream classification pipelines, preprocessing scripts, and evaluation benchmarks.
