# Data License and Ethics Compliance Report

## 1. Selected Datasets & License Terms

### Primary Cohort: M&Ms (Multi-Centre, Multi-Vendor & Multi-Disease Cardiac Image Segmentation)
- **Original Source:** Universitat de Barcelona / M&Ms Challenge (`https://www.ub.edu/mnms/`)
- **Mirror Used:** `https://huggingface.co/datasets/viennh2012/cardiac_cine_mnms`
- **License / Usage Terms:** Distributed for **non-commercial academic research and educational use only** under M&Ms Challenge terms. Must not be used for clinical diagnosis, patient management, or commercial exploitation, and no re-identification attempts are permitted.
- **Mandatory Attribution:** Campello VM, Gkontra P, Izquierdo C, et al. *"Multi-Centre, Multi-Vendor and Multi-Disease Cardiac Segmentation: The M&Ms Challenge."* *IEEE Transactions on Medical Imaging*, 40(12):3543–3554 (2021). DOI: `10.1109/tmi.2021.3090082`.

### External Validation & Novel-Pathology OOD Cohort: ACDC (Automated Cardiac Diagnosis Challenge)
- **Original Source:** CREATIS / University Hospital of Dijon (`https://www.creatis.insa-lyon.fr/Challenge/acdc/databases.html`)
- **Mirror Used:** `https://huggingface.co/datasets/mathpluscode/ACDC`
- **License / Usage Terms:** **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (`CC BY-NC-SA 4.0`)** as documented in the dataset card. Strictly non-commercial research use; proper attribution required.
- **Mandatory Attribution:** Bernard O, Lalande A, Zotti C, et al. *"Deep Learning Techniques for Automatic MRI Cardiac Multi-Structures Segmentation and Diagnosis: Is the Problem Solved?"* *IEEE Transactions on Medical Imaging*, 37(11):2514–2525 (2018). DOI: `10.1109/tmi.2018.2837502`.

## 2. Foundation Model & Third-Party Code Compliance

- **Triad (`wangshansong1/Triad`):** Official repository displays an MIT badge in `README.md` (with upstream Meta DeiT/BEiT license headers in pretraining utilities and Apache-2.0 dependencies `MONAI` and `dynamic-network-architectures`). No raw patient volumes from `Triad-129K` are redistributed.
- **Redistribution Policy:** Raw `.nii.gz` files and `.pth` checkpoints are excluded from git tracking via `.gitignore` (`data/raw/`, `checkpoints/*.pth`); reproducibility is provided via `DATASET_DOWNLOAD_SCRIPT.py` and SHA-256 verification.

## 3. Clinical & Ethical Scope

All data are retrospective, fully de-identified public challenge MRI cohorts. All manuscripts and reports explicitly state that this work is **retrospective methodological research**, not a clinically validated medical device.
