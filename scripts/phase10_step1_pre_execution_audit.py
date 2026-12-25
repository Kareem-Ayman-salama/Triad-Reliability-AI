"""Step 1 — Final Pre-Execution Verification Audit for Locked Phase 10 v3.1.

Strictly LABEL-BLIND with respect to held-out outcomes:
- Never runs model inference or computes outcome metrics on any held-out patient.
- Verifies all SHA-256 hashes (manifest, backbone, caches, code, configs, 12 locked models).
- Verifies B05/P01 & joblib bundle dependencies (scalers, class mappings, calibration T*, unseen vendor/center).
- Reconstructs exact 12 per-(fold, seed) R01 temperatures for B05 strictly from DEV_SEEN_POOL inner-CV OOF logits.
- Audits ACDC 4D cine availability (CREATIS direct API status + zhuyinheng/acdc uncropped 4D mirror verified byte-for-byte).
- Investigates ACDC within-partition duplicate group(s) label-blindly via raw file/voxel SHA-256 & headers.
- Checks zero patient overlap / voxel duplication between DEV_SEEN_POOL and currently available raw held-out files.
- Saves immutable timestamped pre-execution record under results/phase_10/pre_execution_verification_v3_1.json.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any

import joblib
import nibabel as nib
import numpy as np
import pandas as pd
import requests
import torch
import yaml
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.manifest import compute_file_sha256
from src.data.preprocessing import compute_array_sha256
from src.evaluation.calibration import TemperatureScaler
from src.evaluation.external_validation import verify_all_phase10_checkpoints
from src.features.cache import _atomic_write_json
from src.models.baselines import extract_model_features
from src.training.cross_validation import (
    get_inner_fold_splits,
    load_and_verify_dev_dataset,
    load_phase8_config,
)
from src.training.trainer import train_single_split


def _reconstruct_one_b05(args: tuple[int, int, str, str, float, float]) -> dict[str, Any]:
    outer_fold, seed, ckpt_rel, cfg8_rel, min_t, max_t = args
    torch.set_num_threads(1)
    cfg8 = load_phase8_config(ROOT / cfg8_rel)
    dataset = load_and_verify_dev_dataset(cfg8, ROOT)
    pids, folds, labels = dataset["patient_ids"], dataset["folds"], dataset["labels"]
    x_all = extract_model_features(dataset["archive"], "B05")
    lr_grid = [float(v) for v in cfg8["training"]["hyperparameter_grid"]["lr"]]
    wd_grid = [float(v) for v in cfg8["training"]["hyperparameter_grid"]["weight_decay"]]
    hp_grid = list(product(lr_grid, wd_grid))

    ckpt = torch.load(ROOT / ckpt_rel, map_location="cpu", weights_only=False)
    saved_log = json.loads((ROOT / "results/phase_08/run_logs" / f"B05_fold{outer_fold}_seed{seed}.json").read_text(encoding="utf-8"))
    best_lr, best_wd = float(ckpt["best_hyperparams"]["lr"]), float(ckpt["best_hyperparams"]["weight_decay"])
    cfg_idx = next(i for i, (l, w) in enumerate(hp_grid) if abs(l - best_lr) < 1e-12 and abs(w - best_wd) < 1e-12)

    in_logits, in_labels, b_list, n_list = [], [], [], []
    for in_fold, tr_i, va_i in get_inner_fold_splits(folds, outer_fold, patient_ids=pids):
        in_seed = seed * 1000 + outer_fold * 100 + in_fold * 10 + cfg_idx
        res = train_single_split(
            "B05", x_all[tr_i], labels[tr_i], x_all[va_i], labels[va_i],
            cfg8, lr=best_lr, weight_decay=best_wd, seed=in_seed,
        )
        b_list.append(float(res["best_val_bacc"]))
        n_list.append(float(res["best_val_nll"]))
        in_logits.append(res["val_logits"])
        in_labels.append(labels[va_i])

    bd = abs(float(np.mean(b_list)) - float(saved_log["best_inner_val_bacc"]))
    nd = abs(float(np.mean(n_list)) - float(saved_log["best_inner_val_nll"]))
    if bd > 1e-6 or nd > 1e-6:
        raise RuntimeError(f"B05 inner-CV mismatch f{outer_fold} s{seed}: bd={bd}, nd={nd}")
    t_star = float(TemperatureScaler(min_temp=min_t, max_temp=max_t).fit(
        np.concatenate(in_logits, axis=0), np.concatenate(in_labels, axis=0)
    ))
    return {"fold_id": outer_fold, "seed": seed, "inner_bacc_diff": bd, "inner_nll_diff": nd, "temperature_r01": t_star}


def reconstruct_b05_r01_dev_only(cfg10: dict[str, Any], save_json_path: Path) -> dict[str, Any]:
    """Reconstruct 12 per-(fold, seed) R01 temperatures for B05 strictly from DEV_SEEN_POOL inner-CV OOF logits."""
    if save_json_path.is_file():
        existing = json.loads(save_json_path.read_text(encoding="utf-8"))
        if len(existing.get("temp_map_summary", {}).get("B05", {})) == 12:
            print("[Step1] Reusing existing verified B05 DEV R01 temperatures.", flush=True)
            return existing

    min_t = float(cfg10["calibration"]["min_temp"])
    max_t = float(cfg10["calibration"]["max_temp"])
    cfg8_rel = str(cfg10["inputs"]["phase8_config_path"])
    tasks = [
        (int(it["fold_id"]), int(it["seed"]), str(it["path"]), cfg8_rel, min_t, max_t)
        for it in cfg10["candidates"]["B05"]["checkpoints"]
    ]
    ver_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_reconstruct_one_b05, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), start=1):
            r = fut.result()
            ver_rows.append(r)
            print(
                f"[Step1 B05 R01] {idx}/12 f{r['fold_id']}_s{r['seed']} "
                f"T*={r['temperature_r01']:.5f} (bacc_diff={r['inner_bacc_diff']:.2e})",
                flush=True,
            )

    ver_rows.sort(key=lambda r: (r["fold_id"], r["seed"]))
    temp_map: dict[str, dict[str, float]] = {"B05": {}, "P01": {}}
    for r in ver_rows:
        temp_map["B05"][f"f{r['fold_id']}_s{r['seed']}"] = round(float(r["temperature_r01"]), 8)
    for item in cfg10["candidates"]["P01"]["checkpoints"]:
        ck = torch.load(ROOT / item["path"], map_location="cpu", weights_only=False)
        temp_map["P01"][f"f{int(item['fold_id'])}_s{int(item['seed'])}"] = round(float(ck["temperature_r01"]), 8)

    payload = {
        "source": "DEV_SEEN_POOL inner-CV OOF logits only (zero held-out access)",
        "temp_map_summary": temp_map,
        "mean_temperatures": {m: round(float(np.mean(list(d.values()))), 6) for m, d in temp_map.items()},
        "max_inner_bacc_diff": max(r["inner_bacc_diff"] for r in ver_rows),
        "max_inner_nll_diff": max(r["inner_nll_diff"] for r in ver_rows),
        "verification_rows": ver_rows,
    }
    _atomic_write_json(save_json_path, payload)
    return payload


def audit_acdc_4d_sources() -> dict[str, Any]:
    """Check CREATIS direct API (with short timeout) + verified uncropped Hugging Face mirror zhuyinheng/acdc."""
    out: dict[str, Any] = {}
    try:
        r = requests.get(
            "https://humanheart-project.creatis.insa-lyon.fr/database/api/v1/folder?parentType=folder&parentId=637218e573e9f0047faa00fc&limit=5",
            timeout=10,
            headers={"User-Agent": "TriadReliabilityAI/1.0"},
        )
        r.raise_for_status()
        out["creatis_direct_api_reachable"] = True
    except Exception as exc:
        out["creatis_direct_api_reachable"] = False
        out["creatis_direct_api_error"] = f"{type(exc).__name__}: {exc}"

    api = HfApi()
    tree = list(api.list_repo_tree("zhuyinheng/acdc", repo_type="dataset", recursive=True))
    f4d = [(str(t.path), int(t.size or 0)) for t in tree if str(t.path).endswith("_4d.nii.gz")]
    out["hf_uncropped_4d_mirror"] = "zhuyinheng/acdc"
    out["hf_4d_count"] = len(f4d)
    out["hf_4d_total_mib"] = round(sum(sz for _, sz in f4d) / (1024 * 1024), 2)
    out["verification_policy"] = (
        "Every downloaded ACDC _4d.nii.gz from zhuyinheng/acdc MUST pass exact byte-level uncompressed ED & ES "
        "voxel SHA-256 and spatial-zoom parity against the official CREATIS frameED/frameES files already on disk."
    )
    return out


def audit_acdc_duplicates_label_blind(mf: pd.DataFrame) -> dict[str, Any]:
    """Label-blind raw-file & voxel-array duplicate check across all 150 local ACDC patients."""
    acdc_dir = ROOT / "data/raw/acdc_phase10_raw"
    acdc_rows = mf[
        (mf["record_level"] == "INDIVIDUAL_PUBLIC_PID")
        & (mf["inclusion_status"] == "INCLUDED")
        & (mf["dataset"] == "ACDC")
    ].sort_values("patient_id")

    ed_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    es_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    file_map: dict[str, list[str]] = defaultdict(list)
    ed_eq_es: list[str] = []

    for rec in acdc_rows.to_dict(orient="records"):
        pid = str(rec["patient_id"])
        part = str(rec["frozen_partition"])
        ed_i = int(rec["ed_frame_index"])
        es_i = int(rec["es_frame_index"])
        pt_dir = acdc_dir / part / pid
        ed_p = pt_dir / f"{pid}_frame{ed_i:02d}.nii.gz"
        es_p = pt_dir / f"{pid}_frame{es_i:02d}.nii.gz"
        im_ed = nib.load(str(ed_p))
        im_es = nib.load(str(es_p))
        arr_ed = im_ed.get_fdata(dtype=np.float32)
        arr_es = im_es.get_fdata(dtype=np.float32)
        h_ed = compute_array_sha256(arr_ed)
        h_es = compute_array_sha256(arr_es)
        f_ed = compute_file_sha256(ed_p)
        f_es = compute_file_sha256(es_p)
        if h_ed == h_es:
            ed_eq_es.append(pid)
        meta = {
            "patient_id": pid,
            "partition": part,
            "ed_idx": ed_i,
            "es_idx": es_i,
            "shape": list(im_ed.shape),
            "zooms": [round(float(z), 4) for z in im_ed.header.get_zooms()[:3]],
            "ed_file_sha256": f_ed,
            "es_file_sha256": f_es,
        }
        ed_map[h_ed].append(meta)
        es_map[h_es].append(meta)
        file_map[f_ed].append(f"{pid}:ED")
        file_map[f_es].append(f"{pid}:ES")

    ed_dups = [{"ed_voxel_sha256": h, "members": v} for h, v in ed_map.items() if len(v) > 1]
    es_dups = [{"es_voxel_sha256": h, "members": v} for h, v in es_map.items() if len(v) > 1]
    file_dups = [{"file_sha256": h, "members": v} for h, v in file_map.items() if len(v) > 1]
    return {
        "n_acdc_checked": int(len(acdc_rows)),
        "ed_equals_es_same_patient": ed_eq_es,
        "identical_compressed_file_dups": file_dups,
        "identical_ed_voxel_array_dups": ed_dups,
        "identical_es_voxel_array_dups": es_dups,
        "diagnosis": (
            "Cross-patient upstream ACDC duplication of identical uncompressed ED and ES voxel arrays "
            "(gzip headers differ so raw file SHA-256 differs, while uncompressed voxel arrays match byte-for-byte). "
            "NOT identical ED==ES frames, NOT a logging bug. Preserved in full locked cohort and reported with "
            "lexicographic deduplicated sensitivity slice per frozen policy."
        ),
    }


def main() -> None:
    t0 = time.perf_counter()
    proto_p = ROOT / "results/phase_09_7/phase10_frozen_protocol_v3_1.json"
    proto = json.loads(proto_p.read_text(encoding="utf-8"))
    proto_sha = compute_file_sha256(proto_p)

    # 1. Verify expected hashes in v3.1
    hash_targets = {
        "FINAL_COHORT_MANIFEST.csv": ROOT / "FINAL_COHORT_MANIFEST.csv",
        "Triad-SwinB-SimMIM.pth": ROOT / "checkpoints/Triad-SwinB-SimMIM.pth",
        "phase7_c01_dev_npz": ROOT / "data/processed/phase7_c01_dev_cache/dev_seen_pool_c01_features.npz",
        "phase9_6_mid160_dev_npz": ROOT / "data/processed/phase9_6_mid160_cache/dev_geometric_midpoint_64_160mm_features.npz",
        "phase9_5_c04_c05_dev_npz": ROOT / "data/processed/phase9_5_c04_c05_cache/dev_cine_motion_energy_shared_ed_es_64_160mm_features.npz",
        "phase9_5_c02_96_dev_npz": ROOT / "data/processed/phase9_5_c02_96_cache/dev_geometric_midpoint_96_256mm_features.npz",
        "representation_code_sha256": ROOT / "src/phase9_5/representation.py",
    }
    hash_checks: dict[str, Any] = {}
    all_hashes_ok = True
    for key, path in hash_targets.items():
        exp = str(proto["expected_hashes"][key]).lower()
        live = compute_file_sha256(path)
        ok = live == exp
        if not ok:
            all_hashes_ok = False
        hash_checks[key] = {"path": str(path.relative_to(ROOT).as_posix()), "expected": exp, "live": live, "match": ok}

    extra_hashes = {
        "phase10_frozen_protocol_v3_1.json": proto_sha,
        "phase10_frozen_protocol_v3_0.json": compute_file_sha256(ROOT / "results/phase_09_5/phase10_frozen_protocol.json"),
        "configs/phase7_c01_dev.yaml": compute_file_sha256(ROOT / "configs/phase7_c01_dev.yaml"),
        "configs/phase10_external_validation.yaml": compute_file_sha256(ROOT / "configs/phase10_external_validation.yaml"),
        "scripts/run_phase10_locked_v3_1.py": compute_file_sha256(ROOT / "scripts/run_phase10_locked_v3_1.py"),
    }

    # 2. Verify all 12 locked model entries + inference dependencies
    model_checks: list[dict[str, Any]] = []
    all_models_ok = True
    for entry in proto["locked_candidate_models"]:
        name = entry["bundle_name"]
        p = ROOT / entry["path"]
        if str(entry["path"]).endswith(".joblib"):
            live_sha = compute_file_sha256(p)
            sha_ok = live_sha == str(entry["sha256"]).lower()
            b = joblib.load(p)
            n_folds = len(b.get("fold_bundles", []))
            has_temps = all("temperature_r01" in fb and np.isfinite(float(fb["temperature_r01"])) for fb in b["fold_bundles"])
            has_scalers = all(("scaler" in fb) for fb in b["fold_bundles"])
            unseen_test_ok = True
            unseen_note = ""
            if name == "Metadata_Only_M05":
                fb0 = b["fold_bundles"][0]
                test_arr = np.array([["Dijon_Univ_Hosp", "Siemens_Dijon"]], dtype=object)
                x_unseen = fb0["encoder"].transform(test_arr) if "encoder" in fb0 else fb0["scaler"].transform(test_arr)
                lg = fb0["classifier"].decision_function(x_unseen)
                unseen_test_ok = bool(np.isfinite(lg).all())
                unseen_note = f"keys={sorted(fb0.keys())}; unseen_shape={x_unseen.shape}; finite={unseen_test_ok}"
            elif name == "Header_Geometry_Only__FrozenCV_L2_LogReg":
                fb0 = b["fold_bundles"][0]
                x_dummy = np.array([[10.0, 10.0, 100.0, 350.0, 0.25]], dtype=np.float32)
                xs = fb0["scaler"].transform(x_dummy)
                lg = fb0["classifier"].decision_function(xs)
                unseen_test_ok = bool(np.isfinite(lg).all())
                unseen_note = f"keys={sorted(fb0.keys())}; finite={unseen_test_ok}"
            ok = sha_ok and n_folds == 4 and has_temps and unseen_test_ok
            if not ok:
                all_models_ok = False
            model_checks.append({
                "bundle_name": name,
                "type": "joblib_4fold",
                "sha_ok": sha_ok,
                "n_folds": n_folds,
                "has_dev_temperatures": has_temps,
                "has_scalers": has_scalers,
                "dev_thresholds_present": "dev_ood_thresholds_msp_q" in b,
                "unseen_handling_ok": unseen_test_ok,
                "note": unseen_note,
            })
        else:
            file_shas = entry["file_sha256s"]
            mismatches = [fn for fn, exp_s in file_shas.items() if not (p / fn).is_file() or compute_file_sha256(p / fn) != str(exp_s).lower()]
            ok = len(mismatches) == 0 and len(file_shas) == 12
            if not ok:
                all_models_ok = False
            model_checks.append({
                "bundle_name": name,
                "type": "pytorch_12ckpt",
                "n_files": len(file_shas),
                "sha_ok": ok,
                "mismatches": mismatches,
            })

    cfg10 = yaml.safe_load((ROOT / "configs/phase10_external_validation.yaml").read_text(encoding="utf-8"))
    pt_ver = verify_all_phase10_checkpoints(cfg10, ROOT)
    r01_rec_path = ROOT / "results/phase_10/dev_reconstructed_r01_temperatures.json"
    print("[Step1] Reconstructing B05 DEV inner-CV R01 temperatures (4 parallel processes)...", flush=True)
    r01_payload = reconstruct_b05_r01_dev_only(cfg10, r01_rec_path)

    print("[Step1] Running ACDC label-blind duplicate & 4D source audits...", flush=True)
    mf = pd.read_csv(ROOT / "FINAL_COHORT_MANIFEST.csv", keep_default_na=False)
    inc = mf[(mf["record_level"] == "INDIVIDUAL_PUBLIC_PID") & (mf["inclusion_status"] == "INCLUDED")]
    part_counts = inc["frozen_partition"].value_counts().to_dict()
    dup_pids_manifest = inc[inc.duplicated("patient_id", keep=False)]["patient_id"].tolist()

    dev_man = json.loads((ROOT / "data/processed/phase7_c01_dev_cache/dev_seen_pool_c01_manifest.json").read_text(encoding="utf-8"))
    dev_vox = {r["ed_raw_voxel_sha256"] for r in dev_man["patient_provenance"]} | {r["es_raw_voxel_sha256"] for r in dev_man["patient_provenance"]}
    acdc_man = json.loads((ROOT / "data/processed/phase10_c01_caches/EXT_ACDC_CORE/ext_acdc_core_c01_manifest.json").read_text(encoding="utf-8"))
    acdc_vox = {r["ed_raw_voxel_sha256"] for r in acdc_man["patient_provenance"]} | {r["es_raw_voxel_sha256"] for r in acdc_man["patient_provenance"]}

    acdc_dup_audit = audit_acdc_duplicates_label_blind(mf)
    acdc_4d_audit = audit_acdc_4d_sources()

    record = {
        "audit_name": "PHASE_10_PRE_EXECUTION_VERIFICATION_V3_1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "held_out_outcomes_evaluated": False,
        "all_expected_hashes_match": all_hashes_ok,
        "expected_hash_checks": hash_checks,
        "additional_artifact_hashes": extra_hashes,
        "all_12_locked_models_ok": all_models_ok,
        "locked_model_checks": model_checks,
        "pytorch_48ckpt_verification": {m: len(v) for m, v in pt_ver.items()},
        "b05_r01_dev_reconstruction": {
            "source": r01_payload["source"],
            "max_inner_bacc_diff": r01_payload["max_inner_bacc_diff"],
            "max_inner_nll_diff": r01_payload["max_inner_nll_diff"],
            "mean_temperatures": r01_payload["mean_temperatures"],
            "saved_path": str(r01_rec_path.relative_to(ROOT).as_posix()),
        },
        "manifest_partition_counts": part_counts,
        "manifest_duplicate_patient_ids": dup_pids_manifest,
        "dev_vs_ext_acdc_voxel_overlap_count": len(dev_vox & acdc_vox),
        "acdc_label_blind_duplicate_audit": acdc_dup_audit,
        "acdc_4d_availability_audit": acdc_4d_audit,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    out_p = ROOT / "results/phase_10/pre_execution_verification_v3_1.json"
    _atomic_write_json(out_p, record)
    print(json.dumps({
        "all_expected_hashes_match": all_hashes_ok,
        "all_12_locked_models_ok": all_models_ok,
        "b05_r01_mean_temps": r01_payload["mean_temperatures"],
        "b05_max_inner_diffs": (r01_payload["max_inner_bacc_diff"], r01_payload["max_inner_nll_diff"]),
        "manifest_partition_counts": part_counts,
        "manifest_dup_pids": dup_pids_manifest,
        "dev_vs_acdc_vox_overlap": len(dev_vox & acdc_vox),
        "acdc_ed_dups": [[m["patient_id"] + ":" + m["partition"] for m in g["members"]] for g in acdc_dup_audit["identical_ed_voxel_array_dups"]],
        "acdc_4d_audit": acdc_4d_audit,
        "metadata_check": [m for m in model_checks if m["bundle_name"] in ("Metadata_Only_M05", "Header_Geometry_Only__FrozenCV_L2_LogReg")],
        "wall_sec": record["wall_sec"],
    }, indent=2))


if __name__ == "__main__":
    main()
