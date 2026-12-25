"""Stage D — Clinical Feature Baselines (Oracle GT Reference + Condition 1 Audit) on DEV_SEEN_POOL."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase9_5.clinical import (
    download_dev_gt_masks_audit_only,
    evaluate_oracle_clinical_baselines,
    extract_oracle_gt_clinical_features,
)


def main() -> None:
    res_dir = PROJECT_ROOT / "results" / "phase_09_5"
    res_dir.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.read_csv(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv")
    dev_df = (
        manifest_df[
            (manifest_df["record_level"] == "INDIVIDUAL_PUBLIC_PID")
            & (manifest_df["inclusion_status"] == "INCLUDED")
            & (manifest_df["frozen_partition"] == "DEV_SEEN_POOL")
        ]
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    gt_dir = PROJECT_ROOT / "data" / "raw" / "mnms_dev_gt_audit_only"
    dl_meta = download_dev_gt_masks_audit_only(dev_df, gt_dir, max_workers=6)
    if dl_meta["errors"]:
        raise RuntimeError(f"GT download errors: {dl_meta['errors'][:5]}")

    feat_df, audit = extract_oracle_gt_clinical_features(dev_df, gt_dir)
    feat_df.to_csv(res_dir / "oracle_gt_clinical_features.csv", index=False)

    sum_df, oof_df, sens_df = evaluate_oracle_clinical_baselines(feat_df, seed=42)
    sum_df.to_csv(res_dir / "clinical_baselines.csv", index=False)
    oof_df.to_csv(res_dir / "oracle_gt_clinical_oof.csv", index=False)
    sens_df.to_csv(res_dir / "oracle_gt_clinical_sensitivity.csv", index=False)

    condition1_audit = {
        "condition_1_status": "UNAVAILABLE_WITHOUT_DATA_LEAKAGE_OR_UNAUDITED_EXTERNAL_WEIGHTS",
        "rationale": (
            "Public pretrained cardiac SAX segmentation checkpoints (CineMA mnms_sax/acdc_sax, "
            "nnU-Net ACDC/M&Ms, MONAI cardiac) were trained directly on M&Ms and/or ACDC labeled "
            "training cohorts (creating direct patient-level data leakage against DEV_SEEN_POOL or "
            "EXT_ACDC_CORE) and/or require GT-mask-cropped inputs. Deploying an M&Ms-trained segmentor "
            "to generate Condition 1 features on M&Ms DEV_SEEN_POOL would violate strict leakage control."
        ),
        "candidates_audited": [
            {
                "name": "CineMA mnms_sax / acdc_sax (Fu et al., 2026)",
                "leakage_risk": "HIGH — fine-tuned directly on M&Ms/ACDC training patients with GT-cropped ROIs",
                "verdict": "EXCLUDED_FOR_CONDITION_1",
            },
            {
                "name": "nnU-Net Task027 ACDC / M&Ms pretrained weights",
                "leakage_risk": "HIGH — trained directly on ACDC/M&Ms labeled folds",
                "verdict": "EXCLUDED_FOR_CONDITION_1",
            },
        ],
        "condition_2_audit": audit,
        "download_meta": dl_meta,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    (res_dir / "stage_d_clinical_audit.json").write_text(json.dumps(condition1_audit, indent=2), encoding="utf-8")
    print("[StageD] ORACLE_GT_CLINICAL_REFERENCE Summary:")
    print(sum_df[["model_id", "balanced_accuracy", "macro_f1", "macro_auroc", "ece_uncal", "ece_cal"]].to_string(index=False))
    print("\n[StageD] Sensitivity (Within-Center & LOCO):")
    print(sens_df.to_string(index=False))
    print("\n[StageD] Physiological Class Means:")
    print(json.dumps(audit["class_means"], indent=2))


if __name__ == "__main__":
    main()
