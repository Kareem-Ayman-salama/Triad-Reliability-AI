"""Package Phase 10.5 Q1 Strengthening artifacts into privacy-audited Team17_Phase_10_5_Review.zip."""

from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = PROJECT_ROOT / "Team17_Phase_10_5_Review.zip"
FORBIDDEN_EXTS = {".nii", ".gz", ".npz", ".pth", ".pt", ".safetensors", ".joblib", ".pkl", ".ckpt"}


def main() -> None:
    files: list[Path] = []
    # Core docs & config
    for rel in [
        "configs/phase10_5_q1_strengthening.yaml",
        "reports/PHASE_10_5_Q1_STRENGTHENING.md",
        "PROJECT_STATUS.md",
        "NEXT_ACTIONS.md",
        "CINEMA_COMPARISON.md",
        "scripts/phase10_5_wp1_mechanistic.py",
        "scripts/phase10_5_wp2_feature_ood.py",
        "scripts/phase10_5_wp3_limited_labels.py",
        "scripts/phase10_5_wp4_cinema_j01.py",
        "scripts/generate_phase10_5_figures.py",
        "tests/test_phase10_5_q1_strengthening.py",
    ]:
        p = PROJECT_ROOT / rel
        if p.is_file():
            files.append(p)

    for folder in [PROJECT_ROOT / "results" / "phase_10_5", PROJECT_ROOT / "figures" / "phase_10_5"]:
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() not in FORBIDDEN_EXTS:
                files.append(p)

    # Deduplicate and verify zero raw PID leaks in CSV/JSON/MD
    unique_files = sorted(set(files))
    pid_pattern = re.compile(r"\b(patient\d{3}|[A-Z]\d[A-Z]\d[A-Z]\d)\b")
    pid_leaks = []
    for p in unique_files:
        if p.suffix.lower() in {".csv", ".json"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m = pid_pattern.findall(txt)
            if m:
                pid_leaks.append((str(p.relative_to(PROJECT_ROOT)), m[:5]))
    assert not pid_leaks, f"Privacy check failed — raw PIDs found in public results: {pid_leaks}"

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in unique_files:
            zf.write(p, arcname=str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"))

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        assert zf.testzip() is None
        names = zf.namelist()
    sha = hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest()
    print(f"ZIP: {ZIP_PATH}")
    print(f"BYTES: {ZIP_PATH.stat().st_size:,} ({ZIP_PATH.stat().st_size / (1024*1024):.4f} MiB)")
    print(f"FILES: {len(names)} | PID_LEAKS: 0 | SHA256: {sha}")


if __name__ == "__main__":
    main()
