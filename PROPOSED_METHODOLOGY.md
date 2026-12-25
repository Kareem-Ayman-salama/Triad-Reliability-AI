# Proposed Minimal Methodology: Phase-Aware Multi-Scale Frozen Triad Adaptation (`P01`)

**Version:** 2.0 (Post-Audit Simplified & Falsifiable Specification — Phase 5 Freeze Candidate)  
**Primary Backbone:** Frozen `Triad-SwinB-SimMIM.pth` (`18,637,362` parameters; `third_party/Triad/QuickStart.py` `TriadHead`, commit `d05cc1d2412e7a733a5b72287033d75ed13d6d11`)  
**Target Environment:** Kaggle NVIDIA Tesla T4 (16 GB VRAM) + Local CPU reproducible cached-feature execution  

---

## 1. Design Philosophy: Minimalism & Falsifiable Complexity

Following independent audit of the earlier speculative proposal and updated 2026 literature (*CineMA*, *Med-DualLoRA*, *Lechuga López et al.*, *Navarro González et al.*), this methodology eliminates unnecessary architectural bells and whistles in the default pipeline. Every component below has an exact tensor contract, minimal trainable parameter footprint (`~0.37M`, `< 2%` of the frozen 18.64M encoder), and explicit ablation baselines (`B01–B05`). **Spectral-norm regularization and manifold-distance abstention (`R02`) are isolated strictly as optional experimental hypotheses**, promoted to final reporting **only** if ablation evidence (`E05`) proves reliable gains over simpler `P01 + R01`.

---

## 2. End-to-End Architecture Pipeline

### Stage A — Mask-Free Preprocessing (Zero GT Localization Leakage)
1. **Input Source (Mandatory Fix Over Phase 3/4 HF Mirrors):** Load raw uncropped 3D End-Diastolic (`ED`) and End-Systolic (`ES`) short-axis (`SAX`) volumes using the clinical phase indices (`ED`, `ES` frames) from raw M&Ms (`OpenDataset` / `zhuyinheng/mnms`) and raw CREATIS ACDC (`Info.cfg` + `_frameXX.nii.gz`) **without reading any `*_gt.nii.gz` segmentation mask**.
2. **Canonical Reorientation:** Convert each 3D volume to `RAS` (`nibabel.as_closest_canonical`) to resolve M&Ms axis heterogeneity (`LIA`, `LIP`, `LPS`, `PIL`, `PIR` vs ACDC `LPS`).
3. **Resampling & Mask-Free Intensity Foreground Normalization:** Resample voxel spacing to harmonized physical resolution (`1.0 × 1.0 × 10.0 mm` for in-plane consistency; optionally evaluate direct whole-FOV vs mask-free central FOV crop `224×224 mm` or Otsu intensity-foreground bounding crop derived strictly from raw MRI signal). Compute `q_low = P_0.5(v[v > 0])` and `q_high = P_99.5(v[v > 0])` per single scan (falling back to all finite voxels if `<10` positive voxels), clamp, scale to `[0.0, 1.0]`, and trilinearly resize to **`(1, 1, 64, 64, 64)`** (primary resolution per Triad Table A.3, with `(1, 1, 96, 96, 96)` sensitivity check in `E05`).

### Stage B — Frozen Multi-Scale Dual-Phase Feature Extraction & Caching
For each patient `i` and phase `phi in {ED, ES}`, pass `x_i^{(phi)} in R^{1 x 1 x D x H x W}` through frozen `TriadHead` (`SwinViT` `use_v2=True`, `feature_size=48`, `.eval()`, `requires_grad=False`) identically for both phases:
- Extract all 5 stage feature tensors `H_{i,s}^{(phi)} = swinViT(x_i^{(phi)})[s]` for `s in {0, 1, 2, 3, 4}` with channel widths **`C = [48, 96, 192, 384, 768]`** and apply 3D global average pooling:
  $$\mathbf{e}_{i,s}^{(\phi)} = \text{GAP}_{3\text{D}}\!\left(\mathbf{H}_{i,s}^{(\phi)}\right) \in \mathbb{R}^{C_s}, \quad \sum_{s=0}^{4} C_s = 1488.$$
- **Single-Pass Deterministic Feature Cache:** Save `{e_{i,0..4}^{ED}, e_{i,0..4}^{ES}}` keyed by `patient_id` + SHA-256 of `(checkpoint_sha256, crop_mode, target_size, qmin, qmax, code_git_sha)`. Across all `530` extracted patient records (`M&Ms + ACDC`), total uncompressed `float32` feature storage is **`< 6.5 MB`**, making downstream training and 5-fold multi-seed cross-validation instantaneous even on CPU.

### Stage C — Per-Stage Normalization & Multi-Scale Phase Fusion (`P01` Core)
Because early (`48-d`) and bottleneck (`768-d`) Swin features differ in scale variance under out-of-organ cardiac shift:
1. Apply **independent shared-across-phase per-stage LayerNorm** `LN_s(·)` to each scale vector BEFORE cross-phase subtraction:
   $$\tilde{\mathbf{e}}_{i,s}^{(\phi)} = \text{LN}_s\!\left(\mathbf{e}_{i,s}^{(\phi)}\right) \in \mathbb{R}^{C_s}, \quad \phi \in \{\text{ED}, \text{ES}\}.$$
2. Form the **per-stage tri-phase representation** capturing static diastole, static systole, and systolic contraction dynamics:
   $$\mathbf{u}_{i,s} = \left[\tilde{\mathbf{e}}_{i,s}^{\text{ED}},\; \tilde{\mathbf{e}}_{i,s}^{\text{ES}},\; \tilde{\mathbf{e}}_{i,s}^{\text{ES}} - \tilde{\mathbf{e}}_{i,s}^{\text{ED}}\right] \in \mathbb{R}^{3 C_s}, \quad \sum_{s=0}^{4} 3 C_s = 4464.$$
3. Apply **factored stage-gated linear projection** (`s = 0..4`) into equal-width stage tokens `d_s = 64`, weighted by learnable normalized scale gates `w = softmax(g) in Delta^4`:
   $$\mathbf{z}_{i,s} = w_s \cdot \mathbf{W}_s \mathbf{u}_{i,s} \in \mathbb{R}^{64}, \qquad \mathbf{z}_i = \left[\mathbf{z}_{i,0}, \dots, \mathbf{z}_{i,4}\right] \in \mathbb{R}^{320}.$$
   *Trainable parameters (Stage C):* `sum_s (3 C_s * 64 + 64) + 5 + 2*sum_s C_s = 289,061` parameters.

### Stage D — Lightweight Residual Feature Adapter & Linear Classifier (`P01`)
Apply a compact pre-normalized residual MLP bottleneck over the fused `320-d` representation (`bottleneck r = 128`, dropout `p = 0.25`):
$$\mathbf{h}_i = \mathbf{z}_i + \gamma \cdot \mathbf{W}_2 \, \text{GELU}\!\left(\text{Dropout}\!\left(\mathbf{W}_1 \, \text{LN}(\mathbf{z}_i)\right)\right) \in \mathbb{R}^{320},$$
followed by the linear classification head:
$$\boldsymbol{\ell}_i = \mathbf{W}_{\text{cls}} \mathbf{h}_i + \mathbf{b}_{\text{cls}} \in \mathbb{R}^{3} \quad (\text{NOR, DCM, HCM}).$$
- **Zero-Disruption Residual Initialization:** Initialize `gamma = 0.1` (or `W_2 = 0` small scale) so initial training starts near the linear probe solution $\mathbf{z}_i$, preventing random gradient spikes under 10%–25% limited-label regimes.
- **Trainable Parameter Summary (`P01`):**
  - Stage norms (`2 * 1488`) + gates (`5`) + factored stage projections (`286,016`) + residual adapter (`82,817`) + linear classifier (`963`) = **`~372,777` trainable parameters (`2.00%` of Triad-SwinB's `18.64M`)**!
  - *(Note: Parameter-matched baseline `B05` uses a standard dense MLP over concatenated `4464-d` inputs, `4464 -> 83 -> 83 -> 3` with LayerNorm/Dropout, yielding `~378k` params within `< 1.5%` of `P01`, isolating factored multi-scale phase gating & residual skip structure from raw parameter capacity.)*
- **Optimization Objective:** Inverse-class-frequency weighted cross-entropy (weights computed **strictly within each training fold**, never on validation/test) with AdamW (`lr = 5e-4`, `weight_decay = 1e-2`, cosine annealing, early stopping on seen-vendor CV validation Balanced Accuracy / NLL).

### Stage E — Validation-Only Confidence Calibration (`R01`)
After freezing the trained adapter and classification head parameters `(theta*)`:
- Fit a single positive scalar temperature parameter `T > 0` (`p_cal = softmax(logits / T)`) using `L-BFGS` minimizing cross-entropy (NLL) **exclusively on seen-vendor out-of-fold / validation logits (`MNMS_SEEN_VENDOR_DEV` CV validation folds)**.
- Unseen vendors (`GE/Canon`), external hospital scans (`ACDC`), and near/novel-OOD scans NEVER touch `T` optimization.

---

## 3. Optional Secondary Research Hypotheses (Conditionally Retained via `E05`)

These mechanisms are **NOT assumed superior upfront** and are strictly quarantined for controlled ablation testing in `E05`:

| Hypothesis ID | Candidate Mechanism | Exact Mathematical Definition | Acceptance / Promotion Rule |
|---|---|---|---|
| **H_spec** (Optional Adapter Regularizer) | **Spectral-Norm Constraint** on adapter linear maps `W_1, W_2` (plus optional L2 anchor toward linear residual) | Constrain $\sigma_{\max}(\mathbf{W}_1), \sigma_{\max}(\mathbf{W}_2) \le c$ ($c=1.0$ via PyTorch `spectral_norm` power iteration), bounding adapter Lipschitz constant $L \le 1 + |\gamma| c^2$ | **Retain ONLY IF** `P01 + H_spec` reduces `ECE` or `AURC` under `10%–25%` scarcity and `GE/Canon` vendor shift without reducing seen/unseen `Balanced Accuracy` beyond `1 SE`. |
| **H_ood (`R02`)** (Optional Selective Prediction) | **Dual Logit–Manifold Abstention Score** (`U(x)`) | Fit regularized shrunk class means $\hat{\boldsymbol{\mu}}_k$ and pooled Ledoit-Wolf covariance $\hat{\boldsymbol{\Sigma}}$ strictly on **training-fold** embeddings $\mathbf{h}_i$ (`NOR, DCM, HCM`). Define Mahalanobis OOD score $d_M(\mathbf{h}) = \min_k \sqrt{(\mathbf{h} - \hat{\boldsymbol{\mu}}_k)^\top \hat{\boldsymbol{\Sigma}}^{-1} (\mathbf{h} - \hat{\boldsymbol{\mu}}_k)}$ and calibrated confidence uncertainty $u_{\text{cal}}(\mathbf{x}) = 1 - \max_k p_{\text{cal}}(y=k \mid \mathbf{x})$. Combine via validation-standardized score $S_{\text{rej}}(\mathbf{x}) = z_{\text{val}}(u_{\text{cal}}) + \beta\, z_{\text{val}}(d_M)$ ($\beta \in \{0.25, 0.5, 1.0\}$ chosen on seen-vendor validation AURC / near-OOD). | **Retain ONLY IF** `R02` achieves statistically superior in-domain/shift `AURC` OR novel-pathology OOD `AUROC` (`ACDC MINF/RV` + `M&Ms` near-OOD) relative to validation-calibrated `R01` `1 - max p_cal` and predictive entropy baselines. If `R01` ties or wins, drop `R02` and report the negative finding honestly. |
