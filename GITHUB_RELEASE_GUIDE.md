# GitHub Publication Guide (Ready-to-Push Clean Repository)

Your local Git repository (`branch: main`) has been initialized, privacy-audited, and committed cleanly with **zero** raw MRI volumes, **zero** GT masks, **zero** model weights (`.pth`/`.safetensors`/`.joblib`), **zero** `.npz` caches, **zero** private prediction CSVs, and **zero** secrets.

## 3 Simple Commands to Publish on GitHub

Open PowerShell inside `D:\Master's Degree\Advanced AI topic\Triad-Reliability-AI` and run:

### Option A — Using GitHub CLI (`gh`, already installed on your PC)
```powershell
gh auth login
gh repo create Triad-Reliability-AI --public --source=. --remote=origin --push --description "Mask-Free Motion-Guided Localization & Locked External Reliability Audit of Frozen 3D MRI Foundation Models (Triad vs CineMA)"
```

### Option B — Manual Push to an Existing Empty GitHub Repo
```powershell
git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/Triad-Reliability-AI.git
git push -u origin main
```

## Final Step Before Journal Submission
Once published, replace `https://github.com/<USERNAME>/Triad-Reliability-AI` with your live repository URL in:
- `manuscript/main.tex` (Data, Code, and Ethics Statement)
- `manuscript/COVER_LETTER_MEDIA.md` (optional link)
- `CITATION.cff` (`repository-code:`)
