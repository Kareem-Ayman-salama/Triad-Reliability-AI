# Manual Implementation Guide (Independent Student Build Blueprint)

**Purpose:** Define exact algorithms, mathematics, module responsibilities, tensor contracts, configuration schemas, and test criteria so the researcher can implement the Phase 6–8 pipeline cleanly and reproducibly **from scratch without using pre-written assignment code**.

---

## 1. Recommended Repository Structure (`src/`, `configs/`, `scripts/`, `tests/`)

Organize new project code cleanly outside unmodified `third_party/Triad/` and Phase 0–4 archive reports:

- `configs/`: Pure YAML specifications locking paths, split IDs, preprocessing params (`target_size=(64,64,64)`, `qmin=0.5`, `qmax=99.5`, `crop_mode="mask_free_center"`), seeds (`[42, 101, 2026]`), `5`-fold CV, label fractions `[0.10, 0.25, 0.50, 1.00]`, and model hyperparameters.
- `src/data/`: Cohort loading, raw streaming/extraction, **mask-free preprocessing**, split enforcement, and deterministic PyTorch datasets.
- `src/features/`: Triad frozen backbone initialization, batched 3D feature extraction, and metadata-hashed disk feature caching.
- `src/models/`: Baseline probes (`B01–B05`), proposed phase-aware multi-scale residual adapter (`P01`), and optional `SpectralNorm` wrapper (`H_spec`).
- `src/calibration/`: Validation-only scalar temperature scaling (`R01`), optional shrunk-covariance Mahalanobis scorer (`R02`), and reliability metrics (`ECE`, `Brier`, `NLL`).
- `src/evaluation/`: Selective prediction metrics (`AURC`, `E-AURC`, `BAcc @ coverage`), OOD detection (`AUROC`, `AUPR`, `FPR@95%TPR`), patient-level stratified bootstrap CIs, and paired hypothesis tests with Holm–Bonferroni correction (`E07`).
- `scripts/`: Thin CLI orchestrators (`build_splits.py`, `extract_features.py`, `run_experiments.py`, `run_stats.py`) reading YAML configs and logging JSON/CSV artifacts + SHA-256 hashes.
- `tests/`: Automated `pytest` suite executing live tensor shapes, freeze invariants, preprocessing math, calibration bounds, and strict leakage prevention guards.

---

## 2. Module Responsibilities & Exact Mathematical Contracts

### 2.1 `src/data/preprocessing.py` — Mask-Free 3D Volume Pipeline
- **Input:** Raw 3D/4D `.nii.gz` path + integer `frame_index` (`ED` or `ES`). **Must reject or forbid opening any `*_gt.nii.gz` file.**
- **Processing Steps:**
  1. Load volume with `nibabel.load` -> if 4D, slice temporal frame `vol[..., idx]` (verify 0-based vs 1-based indexing discrepancy between M&Ms `ED` and ACDC `ED` `Info.cfg`!).
  2. Reorient to canonical `RAS` using `nibabel.as_closest_canonical`.
  3. Extract physical spacing `(sx, sy, sz)` from canonical header and resample via trilinear interpolation (`SimpleITK` or `scipy.ndimage.zoom`) to harmonized physical spacing `(1.0, 1.0, 10.0) mm` (or direct target isotropic grid).
  4. Apply **mask-free ROI normalization**: either fixed physical center-crop (`192×192` mm or `224×224` mm centered on geometric image midpoint, NOT GT LV centroid) OR Otsu/percentile intensity foreground bounding box computed strictly from image intensities. Record exact crop parameters in cache metadata.
  5. Robust foreground normalization: take `M = isfinite(V) & (V > 0)` (fallback `isfinite(V)` if `|M| < 10`), compute `q_low = P_0.5(V[M])`, `q_high = P_99.5(V[M])`, clip to `[q_low, q_high]`, scale linearly to `[0.0, 1.0]`.
  6. Trilinear resize (`order=1`) to `(D, H, W) = (64, 64, 64)` (or `(96, 96, 96)` for `E05`). Assert `float32`, finite values, range within `[0.0, 1.0]`.

### 2.2 `src/data/splits.py` — Immutable Patient-Level Partitioning
- Read [COHORT_ACCOUNTING.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/COHORT_ACCOUNTING.csv) and build frozen fold assignments:
  - Partition `DEV_SEEN_POOL` (`N = 155`) using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` stratified jointly by `(pathology, vendor_code)`.
  - Inside each fold's training set (`~124` patients), pre-generate reproducible stratified nested subsets for `p in {0.10, 0.25, 0.50, 1.00}` across 3 sampling seeds (requiring `>= 3` samples/class at `0.10`).
  - Serialize split JSON with deterministic sorted PID lists and SHA-256 checksum; assert pairwise set intersections across `{DEV_SEEN_POOL, TEST_SEEN, TEST_UNSEEN_VENDOR, EXT_ACDC_CORE, OOD_NOVEL_PATH}` equal empty sets.

### 2.3 `src/features/extractor.py` — Frozen Triad Multi-Scale Extractor & Cache
- Initialize `TriadHead` (`feature_size=48, use_checkpoint=False`) from `third_party/Triad/QuickStart.py`, verify checkpoint SHA-256 (`d4dd7fcb...`), load with `strict=True`, set `.eval()` and `param.requires_grad = False` on all 134 tensors.
- Under `torch.no_grad()`, run `H_0..H_4 = encoder.backbone.swinViT(x)` -> apply `F.adaptive_avg_pool3d(H_s, (1, 1, 1)).flatten(1)` -> save tensor dict `{stage_0..stage_4}` per patient for `ED` and `ES` (`(5,)` vectors totaling `1488` floats/phase).
- **Cache Keying:** Store features in an immutable `.npz`/`.pt` file accompanied by `cache_manifest.json` storing `{checkpoint_sha256, crop_mode, target_size, qmin, qmax, pid_list, feature_sha256}`. Downstream scripts must assert exact manifest equality before training!

### 2.4 `src/models/adapters.py` — Baselines (`B01–B05`) & Proposed (`P01`)
All models accept cached stage tensors `e^{ED}_{0..4}, e^{ES}_{0..4}` (and never touch raw 3D volumes during `E01–E04` optimization):
- **`B01` / `B02` (Single-Phase Linear):** Take `e^{ED}_4` or `e^{ES}_4` (`768-d`) -> `LayerNorm(768)` -> `Linear(768, 3)`.
- **`B03` (Dual-Phase Last-Layer Linear):** Concat `[e^{ED}_4, e^{ES}_4]` (`1536-d`) -> `LayerNorm(1536)` -> `Linear(1536, 3)`.
- **`B04` (Multi-Scale Linear):** Per-stage `LayerNorm(C_s)` -> concat `[e^{ED}, e^{ES}, e^{ES}-e^{ED}]` (`4464-d`) -> `Linear(4464, 3)`.
- **`B05` (Parameter-Matched Standard MLP):** Concatenate normalized `4464-d` `[e^{ED}, e^{ES}, e^{ES}-e^{ED}]` -> `Linear(4464, 83) -> LN(83) -> GELU -> Dropout(0.25) -> Linear(83, 83) -> LN(83) -> GELU -> Linear(83, 3)` (`~378k` params, matching `P01` within `<2%`).
- **`P01` (Phase-Aware Multi-Scale Residual Adapter):**
  1. For each scale `s in {0..4}` (`C_s in [48, 96, 192, 384, 768]`): apply shared `LN_s(·)` to both `e^{ED}_s` and `e^{ES}_s`.
  2. Build per-stage triple `u_s = [e~^{ED}_s, e~^{ES}_s, e~^{ES}_s - e~^{ED}_s]` (`3 C_s`-d).
  3. Project each stage `z_s = softmax(g)_s * W_s(u_s)` (`W_s: 3 C_s -> 64`, learnable logit vector `g in R^5`) and concatenate -> `z in R^{320}` (`289k` params).
  4. Apply residual bottleneck (`r = 128`, `gamma` initialized at `0.1`): `h = z + gamma * W_2(GELU(Dropout(W_1(LN(z)))))` (`~83k` params).
  5. Apply linear classifier head `logits = W_cls(h) + b_cls` (`963` params). Total `~373k` trainable params (`2.0%` of `18.64M`).
  6. **Optional Toggle (`H_spec`):** Wrap `W_1, W_2` in `torch.nn.utils.parametrizations.spectral_norm` ONLY when running the `E05` spectral ablation flag!

### 2.5 `src/calibration/` & `src/evaluation/`
- **Temperature Scaling (`R01`):** Implement convex optimization over scalar `log_T` (`T = exp(log_T)`) via `torch.optim.LBFGS` minimizing Cross-Entropy (`NLL`) on **pooled or fold-specific seen-vendor validation logits (`DEV_SEEN_POOL` OOF val)**. Clamp `T in [0.05, 10.0]` for numerical stability.
- **Optional Mahalanobis Scorer (`R02`):** Use `sklearn.covariance.LedoitWolf` on **training-fold** adapted representations `h_i` (`N_tr x 320`) per class mean `mu_k` (`k=0,1,2`), compute `d_M(x) = min_k (h - mu_k)^T Sigma^{-1} (h - mu_k)`. Normalize `(1 - max p_cal)` and `sqrt(d_M)` using mean/std of the seen-vendor validation fold (`z_val`) and tune `beta` in `{0.0, 0.25, 0.5, 1.0}` strictly via seen-vendor CV validation!
- **Metrics:** Compute `balanced_accuracy_score`, `roc_auc_score(multi_class='ovr', average='macro')`, `f1_score(average='macro')`, `matthews_corrcoef`, `brier_score` (multi-class `sum_k (p_k - y_k)^2`), `NLL`, `15`-bin `ECE`, `AURC` (`sklearn.metrics.auc` on `1 - risk(coverage)` or sorted confidence risk curve from `1/N` to `1.0`), `E-AURC`, `BAcc @ coverage={0.70, 0.80}`, `OOD AUROC / FPR@95%TPR`, and `10,000`-resample stratified patient bootstrap CIs + Holm–Bonferroni adjusted p-values (`scipy`, `statsmodels`).

---

## 3. Mandatory Automated Test Suite (`tests/`, Must Replace Static JSON Tests)

Before accepting Phase 6 implementation and launching Kaggle runs, `pytest` must pass **live behavioral tests** on synthetic tensors and verified sample NIfTIs:
1. `test_mask_free_preprocessing_never_opens_gt`: Mock/wrap `nibabel.load` or inspect call args verifying no `*_gt.nii.gz` path is opened and orientation becomes `RAS`.
2. `test_triad_freeze_invariant`: Run 5 gradient steps on `P01` + frozen `TriadHead`, assert `max(|w_after - w_before|) == 0.0` for all 134 backbone tensors and exact determinism across repeated runs.
3. `test_param_match_b05_vs_p01`: Verify `abs(params(P01) - params(B05)) / params(P01) <= 0.05` and `params(P01) / params(TriadHead) < 0.05`.
4. `test_zero_patient_overlap_and_fold_isolation`: Load split manifest, verify 0 intersection across `DEV_SEEN_POOL`, `TEST_SEEN`, `TEST_UNSEEN_VENDOR`, `EXT_ACDC_CORE`, `OOD_NOVEL_PATH`, and verify temperature fitting modifies only scalar `T` without reading test splits.
5. `test_metrics_exactness`: Verify `ECE == 0.0` on perfectly calibrated toy probabilities, `AURC` shrinks when error-prone samples receive lower confidence, and bootstrap CI covers point estimate.
