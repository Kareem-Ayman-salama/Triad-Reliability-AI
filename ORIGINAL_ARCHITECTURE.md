# Original Architecture Specification

This document records the exact architectural details verified by cross-referencing the 2026 *Medical Image Analysis* publication (`PMC13195526`) with the official source files in `third_party/Triad/`.

## 1. Backbone 1: `Swin` / `TriadHead` (Swin-B 3D)

Defined in `third_party/Triad/QuickStart.py` (lines 12–57) and `simmim_advanced.py` (lines 75–140), wrapping `monai.networks.nets.swin_unetr.SwinTransformer` (`SwinViT`):

- **Input Tensor:** `(B, 1, D, H, W)` (single-channel 3D volume; paper classification uses `64x64x64` or `96x96x96`; `QuickStart.py` tests `(1, 1, 96, 96, 96)`). Note: spatial dimensions should be divisible by `patch_size * 2^4 = 32` for clean hierarchical windowing, or handled by MONAI's internal padding (`96 = 32*3`, `64 = 32*2`).
- **Configuration Parameters (`QuickStart.py`):**
  - `spatial_dims = 3`
  - `in_chans = 1`
  - `embed_dim` (`feature_size`) = `48`
  - `patch_size = (2, 2, 2)`
  - `window_size = (7, 7, 7)`
  - `depths = [2, 2, 2, 2]`
  - `num_heads = [3, 6, 12, 24]`
  - `mlp_ratio = 4.0`
  - `qkv_bias = True`
  - `norm_layer = torch.nn.LayerNorm`
  - `use_v2 = True` (adds residual conv blocks `layers1c`..`layers4c` before each Swin stage)
  - `use_checkpoint = True` (optional activation checkpointing for memory savings)
- **Hierarchical Feature Maps (`swinViT(x_in)` outputs 5 tensors):**
  - Stage 0 (`x0`): `C = 48`, spatial `D/2 x H/2 x W/2`
  - Stage 1 (`x1`): `C = 96`, spatial `D/4 x H/4 x W/4`
  - Stage 2 (`x2`): `C = 192`, spatial `D/8 x H/8 x W/8`
  - Stage 3 (`x3`): `C = 384`, spatial `D/16 x H/16 x W/16`
  - Stage 4 (`x4_out`): `C = 768`, spatial `D/32 x H/32 x W/32`
- **Feature Pooling Discrepancy (Paper vs. `QuickStart.py`):**
  - *Paper Sec. 2.2.2:* Pools ONLY the final layer output -> **`768`-dim** vector.
  - *Official `QuickStart.py` `forward_encs(hidden_states_out)`:* Applies `F.adaptive_avg_pool3d(..., (1, 1, 1))` to ALL 5 stage outputs and concatenates along channel dim -> `48 + 96 + 192 + 384 + 768 =` **`1488`-dim** vector!

## 2. Backbone 2: `PlainConvUNet` (nnUNet PlainConvEncoder)

Defined in `third_party/Triad/QuickStart.py` (lines 59–147) and `PlainConvUNet_load.py`, wrapping `dynamic_network_architectures.building_blocks.plain_conv_encoder.PlainConvEncoder`:

- **Input Tensor:** `(B, 1, D, H, W)` (`QuickStart.py` tests `(1, 1, 64, 160, 160)`).
- **Configuration Parameters (`get_Plain_nnUNet`):**
  - `n_stages = 6`
  - `features_per_stage = [32, 64, 128, 256, 320, 320]`
  - `conv_kernel_sizes = 6 * [[3, 3, 3]]`
  - `pool_op_kernel_sizes` (`strides`) = `[[1,1,1], [2,2,2], [2,2,2], [2,2,2], [2,2,2], [2,2,2]]`
  - `n_conv_per_stage = [2, 2, 2, 2, 2, 2]`
  - `conv_bias = True`
  - `norm_op = InstanceNorm3d(eps=1e-5, affine=True)`
  - `nonlin = nn.LeakyReLU(inplace=True)`
- **Hierarchical Feature Maps (`self.encoder(x)` returns 6 skip tensors):**
  - Stage 0..5 channels: `[32, 64, 128, 256, 320, 320]`
- **Feature Pooling:**
  - *Paper Sec. 2.2.2 (final layer only):* **`320`-dim**.
  - *Official `QuickStart.py` `forward_encs(skips)` & `PlainConvUNet_load.py` (`in_dim = 1120`):* Concatenates global-average-pooled outputs of all 6 stages -> `32 + 64 + 128 + 256 + 320 + 320 =` **`1120`-dim**.

## 3. Pretraining-Only Heads (Stripped in Released Checkpoints)

In `simmim_advanced.py`:
- **Reconstruction Decoder (`SimMIMSkip_light.upsample`):** `z_adapter` (1x1x1 Conv3d) + 5 stages of `Conv3d(3x3x3) -> InstanceNorm3d -> LeakyReLU -> Trilinear Upsample(2x)` -> final `1x1x1 Conv3d`.
- **Mask Token:** `mask_token` (`(1, 1, 48)` in `SwinTransformerSkipForSimMIM`) or `mask_token_vol` (`(1, 1, 1, 1, 1)` in `UNetEncoderForMAE`).
- **Text Alignment Head (`ssl_head`):** `Linear(in_dim, 2048) -> BN1d(affine=False, track_running_stats=False) -> ReLU -> Linear(2048, 2048) -> BN1d -> ReLU -> Linear(2048, text_dim)` aligning pooled visual features to frozen Qwen3-Embedding-8B vectors via `LogRatioLoss`.
