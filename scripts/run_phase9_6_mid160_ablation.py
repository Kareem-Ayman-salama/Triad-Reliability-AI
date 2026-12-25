"""Phase 9.6 audit ablation: static geometric-midpoint 160 mm crop (no cine-motion localization).

Isolates whether the C04/C05b gain comes from the motion-based ROI localization or simply
from the tighter 160 mm FOV / 2.5 mm spacing. DEV_SEEN_POOL only; held-out partitions untouched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase9_5.representation import extract_c04_c05_dev_cache


def main() -> None:
    with open(PROJECT_ROOT / "configs" / "phase7_c01_dev.yaml", "r", encoding="utf-8") as f:
        p7_cfg = yaml.safe_load(f)
    manifest_df = pd.read_csv(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv")
    out_dir = PROJECT_ROOT / "data" / "processed" / "phase9_6_mid160_cache"
    npz, roi_df, meta = extract_c04_c05_dev_cache(
        manifest_df,
        p7_cfg,
        raw_dev_dir=PROJECT_ROOT / "data" / "raw" / "mnms_dev_raw",
        cache_dir=out_dir,
        project_root=PROJECT_ROOT,
        target_shape=(64, 64, 64),
        fov_mm=160.0,
        roi_mode="geometric_midpoint",
        limit=None,
        resume=True,
    )
    res_dir = PROJECT_ROOT / "results" / "phase_09_6"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "mid160_extraction_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Mid160] DONE: {npz} | patients={meta['patient_count']} | wall={meta['wall_sec']}s | frozen_ok={meta['encoder_frozen_ok']}")


if __name__ == "__main__":
    main()
