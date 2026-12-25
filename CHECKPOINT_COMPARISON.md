# Official Triad Checkpoint Comparison

All four official checkpoints linked in `third_party/Triad/README.md` were downloaded directly from Google Drive, hashed (SHA-256), instantiated against `third_party/Triad/QuickStart.py` on CPU (`torch==2.15.0+cpu`), and verified with `load_state_dict(..., strict=True)`.

## 1. Checkpoint Verification Summary

| Checkpoint | Google Drive ID | File Size (Bytes / MB) | SHA-256 | Architecture Class | Params | Keys | Strict Load | Concat Feature Dim | Last-Stage Dim |
|---|---|---|---|---|---:|---:|---|---:|---:|
| `Triad-SwinB-SimMIM.pth` | `1icLjmSpTdEAA9kEW3BWHnAYv-hsXMYxS` | `82,125,944` (82.13 MB) | `d4dd7fcb510b886ac15094ea129cefad5718476935617db158b144f0b6d21922` | `TriadHead` (`SwinViT`, `embed_dim=48`, `use_v2=True`) | 18,637,362 | 134 | `<All keys matched successfully>` | 1,488 | 768 |
| `Triad-SwinB-MAE.pth` | `1F_6TNrCxPyqk-bPzXj0HHLxFy9mbNzjl` | `82,123,278` (82.12 MB) | `1b184cd9ffd9a43a105be3c51382377d96159dc38e9380309a387afee286243c` | `TriadHead` (`SwinViT`, `embed_dim=48`, `use_v2=True`) | 18,637,362 | 134 | `<All keys matched successfully>` | 1,488 | 768 |
| `Triad-PlainConvUNet-SimMIM.pth` | `1EkrYbuNI64yi1_Yl4JZUM5yZ5K0mHzR3` | `56,123,150` (56.12 MB) | `86e21efba811f09942b02b9cd8b27f1b800dc08adb24985627c37ed7b2f9d9db` | `PlainConvUNet` (`PlainConvEncoder`, 6 stages) | 14,025,120 | 96 | `<All keys matched successfully>` | 1,120 | 320 |
| `Triad-PlainConvUNet-MAE.pth` | `1Mc5owEFhWkroe5Hjnk7Ex8v6Z-aBKF3U` | `56,122,358` (56.12 MB) | `bb0df9d7ba86ef10ed4bf0c216f8c696f38f4487772d16849350939299e100e5` | `PlainConvUNet` (`PlainConvEncoder`, 6 stages) | 14,025,120 | 96 | `<All keys matched successfully>` | 1,120 | 320 |

*(Note: For `PlainConvUNet`, `state_dict()` serializes 28,050,240 elements because `dynamic_network_architectures` registers both `convs.*.conv` and `all_modules.*` aliases for the 14,025,120 unique model parameters.)*

## 2. Stage Output Shapes (`(1, 1, 96, 96, 96)` and `(1, 1, 64, 64, 64)`)

- **`Swin-B` (`TriadHead`):**
  - Input `(1, 1, 96, 96, 96)`: `[1,48,48,48,48]`, `[1,96,24,24,24]`, `[1,192,12,12,12]`, `[1,384,6,6,6]`, `[1,768,3,3,3]`.
  - Input `(1, 1, 64, 64, 64)`: `[1,48,32,32,32]`, `[1,96,16,16,16]`, `[1,192,8,8,8]`, `[1,384,4,4,4]`, `[1,768,2,2,2]`.
- **`PlainConvUNet`:**
  - Input `(1, 1, 96, 96, 96)`: `[1,32,96,96,96]`, `[1,64,48,48,48]`, `[1,128,24,24,24]`, `[1,256,12,12,12]`, `[1,320,6,6,6]`, `[1,320,3,3,3]`.
  - Input `(1, 1, 64, 64, 64)`: `[1,32,64,64,64]`, `[1,64,32,32,32]`, `[1,128,16,16,16]`, `[1,256,8,8,8]`, `[1,320,4,4,4]`, `[1,320,2,2,2]`.

## 3. Selection Decision

- **Primary Checkpoint:** **`Triad-SwinB-SimMIM.pth`**
  - **Justification:** (1) In the published 2026 *Medical Image Analysis* paper (Table 5 & Section 5), `Swin-B` consistently outperforms `PlainConvUNet` on 3D classification across all MRI benchmarks, and `SimMIM` outperforms unmasked reconstruction on ADNI, OrganMNIST3D, and LLD-MMRI while matching BreastDM; (2) at 18.64M parameters (82.13 MB), it loads cleanly with `strict=True`, runs efficiently on Kaggle T4 (16 GB VRAM), and exposes rich 5-scale hierarchical features (`1,488`-dim concatenated vs. `768`-dim final stage) ideally suited for parameter-efficient multi-scale feature adaptation.
- **Secondary Comparison Checkpoint (Optional Ablation/Baseline):** `Triad-PlainConvUNet-SimMIM.pth` (14.03M params, 56.12 MB) or `Triad-SwinB-MAE.pth` (82.12 MB) for backbone/pretraining sensitivity checks if budget permits.
