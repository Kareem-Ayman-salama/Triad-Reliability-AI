"""Reproducible downloader for the M&Ms and ACDC 3D cardiac cine MRI datasets.

Uses direct HTTPS streaming from Hugging Face dataset endpoints with retry logic
(bypassing hf-xet CAS reconstruction errors observed on Windows) and writes
verified patient-level manifests for both cohorts.

Usage:
    python DATASET_DOWNLOAD_SCRIPT.py --output-dir data/raw --mode sample
    python DATASET_DOWNLOAD_SCRIPT.py --output-dir data/raw --mode full
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import pandas as pd
import requests


MNMS_REPO = "viennh2012/cardiac_cine_mnms"
ACDC_REPO = "mathpluscode/ACDC"


def download_hf_file(
    session: requests.Session,
    repo_id: str,
    rel_path: str,
    dest: Path,
    max_retries: int = 4,
) -> bool:
    """Download a file from a Hugging Face dataset repo if not already present."""
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{rel_path}"
    for attempt in range(max_retries):
        try:
            with session.get(url, stream=True, timeout=45) as resp:
                if resp.status_code == 404:
                    return False
                resp.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
                tmp.replace(dest)
                return True
        except Exception as exc:
            if attempt == max_retries - 1:
                raise RuntimeError(f"Failed downloading {url}: {exc}") from exc
            time.sleep(1.5 * (attempt + 1))
    return False


def fetch_mnms(session: requests.Session, out_dir: Path, mode: str) -> None:
    """Fetch M&Ms metadata and ED/ES 3D NIfTI volumes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dfs = []
    for split in ["train", "val", "test"]:
        csv_path = out_dir / f"{split}.csv"
        download_hf_file(session, MNMS_REPO, f"{split}.csv", csv_path)
        df = pd.read_csv(csv_path)
        df["official_split"] = split
        dfs.append(df)
    all_df = pd.concat(dfs, ignore_index=True)

    if mode == "sample":
        core = all_df[all_df["pathology"].isin(["NOR", "DCM", "HCM"])].copy()
        picked = []
        for cls in ["NOR", "DCM", "HCM"]:
            sub = core[core["pathology"] == cls]
            per_v = [sub[sub["vendor_name"] == v].iloc[:2] for v in ["Siemens", "Philips", "GE", "Canon"] if len(sub[sub["vendor_name"] == v]) > 0]
            cand = pd.concat(per_v).drop_duplicates("pid")
            if len(cand) < 8:
                cand = pd.concat([cand, sub[~sub["pid"].isin(cand["pid"])].iloc[: 8 - len(cand)]])
            picked.append(cand.iloc[:8])
        target_df = pd.concat(picked, ignore_index=True)
        target_df.to_csv(out_dir / "sample_manifest.csv", index=False)
    else:
        target_df = all_df
        target_df.to_csv(out_dir / "full_manifest.csv", index=False)

    downloaded = 0
    for _, row in target_df.iterrows():
        for col in ["sax_ed", "sax_es"]:
            rel = str(row[col])
            if rel and rel != "nan" and download_hf_file(session, MNMS_REPO, rel, out_dir / rel):
                downloaded += 1
    print(f"[M&Ms:{mode}] Verified/downloaded {downloaded} NIfTI volumes for {len(target_df)} patients.")


def fetch_acdc(session: requests.Session, out_dir: Path, mode: str) -> None:
    """Fetch ACDC metadata and ED/ES 3D NIfTI volumes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dfs = []
    for split in ["train", "test"]:
        csv_path = out_dir / f"{split}.csv"
        download_hf_file(session, ACDC_REPO, f"{split}.csv", csv_path)
        df = pd.read_csv(csv_path)
        df["official_split"] = split
        dfs.append(df)
    all_df = pd.concat(dfs, ignore_index=True)

    if mode == "sample":
        picked = [
            all_df[all_df["pathology"] == cls].iloc[:k]
            for cls, k in [("NOR", 3), ("DCM", 3), ("HCM", 3), ("MINF", 2), ("RV", 2)]
        ]
        target_df = pd.concat(picked, ignore_index=True)
        target_df.to_csv(out_dir / "sample_manifest.csv", index=False)
    else:
        target_df = all_df
        target_df.to_csv(out_dir / "full_manifest.csv", index=False)

    downloaded = 0
    for _, row in target_df.iterrows():
        split = row["official_split"]
        pid = row["pid"]
        ed_f = int(row["ed_frame"])
        es_f = int(row["es_frame"])
        for tag, fr in [("sax_ed", ed_f), ("sax_es", es_f)]:
            rel1 = f"{split}/{pid}/{pid}_frame{fr:02d}.nii.gz"
            rel2 = f"{split}/{pid}/{pid}_{tag}.nii.gz"
            if download_hf_file(session, ACDC_REPO, rel1, out_dir / rel1) or download_hf_file(
                session, ACDC_REPO, rel2, out_dir / rel2
            ):
                downloaded += 1
            else:
                raise FileNotFoundError(f"Could not resolve ACDC file for {pid} ({rel1} or {rel2})")
    print(f"[ACDC:{mode}] Verified/downloaded {downloaded} NIfTI volumes for {len(target_df)} patients.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download M&Ms and ACDC 3D cardiac MRI datasets.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"), help="Root output directory")
    parser.add_argument("--mode", choices=["sample", "full"], default="sample", help="Download representative sample or full cohorts")
    args = parser.parse_args()

    suffix = "_sample" if args.mode == "sample" else ""
    session = requests.Session()
    session.headers.update({"User-Agent": "TriadReliabilityResearch/1.0"})

    fetch_mnms(session, args.output_dir / f"mnms{suffix}", args.mode)
    fetch_acdc(session, args.output_dir / f"acdc{suffix}", args.mode)


if __name__ == "__main__":
    main()
