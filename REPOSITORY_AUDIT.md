# Official Repository Audit (`wangshansong1/Triad`)

- **Source URL:** `https://github.com/wangshansong1/Triad`
- **Local Path:** `third_party/Triad/` (unmodified)
- **Pinned Git Commit:** `d05cc1d2412e7a733a5b72287033d75ed13d6d11` (`Revise README for project details and citations`)
- **Recent Commit History:** `d05cc1d`, `e499a4b`, `f643c7a`, `99844d7`, `87f8853`

## 1. File-by-File Inventory

| File | Purpose | Downstream Readiness |
|---|---|---|
| `README.md` | Paper link, Google Drive URLs for 4 checkpoints, BibTeX, MIT badge | Reference only |
| `QuickStart.py` | Minimal encoder wrapper (`TriadHead`/`Swin`, `PlainConvUNet`), `forward_encs`, dummy forward test | Demonstrates loading & feature extraction only; **no classification head or dataloader** |
| `simmim_advanced.py` | Pretraining architecture (`UNetEncoderForMAE`, `SwinTransformerSkipForSimMIM`, `SimMIMSkip_light`, `LogRatioLoss`) | Pretraining only; requires Python >= 3.10 (`int \| None`) |
| `main_pretrain.py` | Distributed SimMIM + LogRatio pretraining entrypoint | Pretraining only; imports `MaskGenerator` referencing global `args` |
| `engine_pretrain.py` | Epoch training loop with `torch.cuda.amp.autocast()` | Hardcodes `.cuda(non_blocking=True)` on lines 80 & 82 (incompatible with CPU) |
| `datasets_three_d.py` | `NpyVolumeDataset` loading `.npy` volumes & `TRIADTEXTNPY` text embeddings | Expects pre-converted `.npy` + text embeddings; `_robust_minmax_foreground` computes percentiles over all finite voxels (including background zeros) |
| `PlainConvUNet_load.py` | Earlier `PlainConvUNet` pretraining script (`in_dim=1120` `logratio_head`) | Pretraining / legacy prototype |
| `patch_three_d.py` | 3D `PatchEmbedThreeD` adapted from `timm` | Unused by `QuickStart.py` / `simmim_advanced.py` |
| `util/misc.py`, `util/lr_sched.py` | Meta DeiT/BEiT distributed utilities, `NativeScalerWithGradNormCount`, cosine LR schedule | Standard pretraining helpers |
| `__init__.py` | Empty package marker | — |

## 2. Classification Pipeline Verification

**Finding:** The official repository **does NOT provide a downstream classification pipeline** (no dataset loaders for clinical NIfTI classification, no preprocessing scripts, no two-layer linear classifier implementation, no training/validation/test split scripts, and no evaluation/calibration code). In Section 3.2 of the paper, the authors note that downstream fine-tuning builds on external VoCo v2 and TransMorph repositories. Therefore, **a clean, self-contained downstream classification, adaptation, and reliability evaluation pipeline must be built from scratch in `src/`**, importing or matching the exact encoder definitions from `third_party/Triad/QuickStart.py`.

## 3. Licensing Audit

- **Repository Code License:** `README.md` displays an **MIT License** badge (`https://opensource.org/licenses/MIT`), **but no standalone `LICENSE` file exists in the repository root**. Moreover, `main_pretrain.py`, `engine_pretrain.py`, `util/misc.py`, and `util/lr_sched.py` retain Meta Platforms, Inc. license headers (from DeiT/BEiT), and `PlainConvEncoder` / `SwinViT` rely on `dynamic-network-architectures` (Apache-2.0) and `MONAI` (Apache-2.0).
- **Checkpoint Availability & Terms:** All 4 `.pth` weights are publicly shared via Google Drive links in `README.md` without an explicit separate model license file (implicitly covered by the academic repo's MIT notice for research/educational use).
- **Action:** Treat `third_party/Triad` strictly as unmodified third-party academic code, attribute Wang et al. (2026) and upstream libraries (`MONAI`, `nnUNet`/`dynamic-network-architectures`, `VoCo`, `DeiT`), and note the missing root `LICENSE` file transparently.
