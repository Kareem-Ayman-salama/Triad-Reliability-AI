# Environment Audit (Phase 0)

**Audit Timestamp:** 2026-12-01  
**Workspace:** `D:\Master's Degree\Advanced AI topic\Triad-Reliability-AI`

## 1. System Hardware & Operating System

| Component | Observed Specification | Notes |
|---|---|---|
| Operating System | Microsoft Windows 11 Pro (Build `10.0.26300`, 64-bit) | Verified via `Win32_OperatingSystem` |
| CPU | Intel(R) Core(TM) i5-9300H CPU @ 2.40GHz | 4 physical cores, 8 logical processors |
| System RAM | ~15.82 GiB (`16,586,916 KB` total visible) | ~1.01 GiB (`1,062,928 KB`) free at initial audit; close memory-heavy apps before large runs |
| Disk (`D:`) | 298.70 GiB free (`320,732,811,264` bytes) | Active project drive |
| Disk (`C:`) | 241.20 GiB free (`258,987,106,304` bytes) | System/cache drive |
| Discrete GPU | NVIDIA Quadro P620 (4.00 GiB VRAM, `4,293,918,720` bytes) | Driver `25.21.14.1972` (NVIDIA `419.72`, dated `2019-03-18`) |
| Integrated GPU | Intel(R) UHD Graphics 630 | Driver `31.0.101.2135` (`2025-03-06`) |

## 2. CUDA & GPU Compatibility Finding

- `nvidia-smi.exe` is located at `C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe` (not on default `PATH`), and executing it returned:
  `NVIDIA-SMI has failed because you are not: a) running as an administrator or b) there is not at least one TCC device in the system`.
- NVIDIA Driver `419.72` (March 2019) supports at most CUDA 10.1 and is incompatible with modern PyTorch 2.x CUDA 11.8/12.x runtimes.
- **Local Execution Mode:** CPU-only via `torch==2.15.0+cpu` (`torch.cuda.is_available() == False`).
- **Target GPU Execution Environment:** Kaggle Notebook with **NVIDIA Tesla T4 (16 GB VRAM)** and modern CUDA drivers. GPU memory and training latency benchmarks will be marked as pending Kaggle execution until actually run on T4.

## 3. Python, Tooling, and Connectivity

| Tool / Resource | Observed Status | Details |
|---|---|---|
| Package Manager | `uv` available | `C:\Users\DELL\.local\bin\uv.exe` |
| Git | `git version 2.54.0.windows.1` | Verified |
| Isolated Environment | `.venv` created via `uv venv .venv --python 3.12.13` | Global Python installations untouched |
| Pre-existing venvs | None in workspace | Workspace was empty prior to initialization |
| Kaggle CLI & Credentials | Not installed / No credentials locally | `~/.kaggle/kaggle.json` (`False`), `~/.config/kaggle/kaggle.json` (`False`); credentials never requested or stored |
| Internet Connectivity | Verified | HTTP 200 verified for GitHub, PubMed Central (`pmc.ncbi.nlm.nih.gov`), Hugging Face (`huggingface.co`), OpenAlex (`api.openalex.org`), CrossRef (`api.crossref.org`), and Google Drive (`drive.google.com`) |

## 4. Exact Python Environment Versions (`.venv`)

Verified via `uv pip freeze --python .venv\Scripts\python.exe` and runtime import check:
- `python`: `3.12.13`
- `torch`: `2.15.0+cpu` (`torchvision==0.29.2+cpu`)
- `monai`: `1.6.2`
- `dynamic-network-architectures`: `0.4.4`
- `timm`: `1.0.22`
- `einops`: `0.8.2`
- `nibabel`: `5.5.0`
- `SimpleITK`: `2.5.8`
- `numpy`: `2.5.4`
- `scipy`: `1.18.1`
- `pandas`: `3.1.2`
- `scikit-learn`: `1.9.1`
- `matplotlib`: `3.11.2`
- `seaborn`: `0.13.2`
- `pytest`: `9.2.0`
- `gdown`: `6.5.2`
- `huggingface-hub`: `2.5.0`
- `pyyaml`: `6.0.4`
- `nbformat`: `5.11.1`
- `openpyxl`: `3.1.5`
