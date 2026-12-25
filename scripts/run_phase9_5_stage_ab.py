"""Execute Phase 9.5 Stage A (Confounding Audit E01-E03) and Stage B (Classical Baselines) on DEV_SEEN_POOL."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.cache import _atomic_write_bytes  # noqa: E402
from src.phase9_5.classical import run_stage_b_classical_baselines  # noqa: E402
from src.phase9_5.confounding import (  # noqa: E402
    run_e01_metadata_baselines,
    run_e02_and_e03_probes_and_sensitivity,
)
from src.training.cross_validation import load_and_verify_dev_dataset, load_phase8_config  # noqa: E402


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    _atomic_write_bytes(path, df.to_csv(index=False).encode("utf-8"))


def _update_execution_state(out_dir: Path, stage_key: str, info: dict) -> None:
    state_p = out_dir / "execution_state.json"
    state = json.loads(state_p.read_text(encoding="utf-8")) if state_p.is_file() else {"stages": {}}
    state["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
    state["stages"][stage_key] = info
    _atomic_write_bytes(state_p, json.dumps(state, indent=2).encode("utf-8"))


def main() -> None:
    t0 = time.perf_counter()
    cfg_m = yaml.safe_load((ROOT / "configs/phase_09_5/phase9_5_master.yaml").read_text(encoding="utf-8"))
    out_dir = ROOT / cfg_m["outputs"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # Strictly loads & verifies DEV_SEEN_POOL (155) only via Phase 8 immutable SHA-256 guard
    cfg8 = load_phase8_config(ROOT / cfg_m["inputs"]["phase8_config"])
    dataset = load_and_verify_dev_dataset(cfg8, ROOT)
    assert len(dataset["patient_ids"]) == 155

    ece_bins = int(cfg_m["experiment"]["ece_bins"])
    n_boot = int(cfg_m["experiment"]["bootstrap_resamples"])
    seed = int(cfg_m["experiment"]["bootstrap_seed"])
    n_perm = int(cfg_m["experiment"]["permutation_resamples"])

    print("[Phase9.5 Stage A] Running E01 metadata baselines & contingency audit...", flush=True)
    t_a0 = time.perf_counter()
    site_dist_df, meta_base_df, meta_oof_df = run_e01_metadata_baselines(
        dataset, ece_bins=ece_bins, n_boot=n_boot, seed=seed
    )
    _write_csv(site_dist_df, out_dir / "site_label_distribution.csv")
    _write_csv(meta_base_df, out_dir / "metadata_baselines.csv")
    _write_csv(meta_oof_df, out_dir / "metadata_oof_predictions.csv")

    print("[Phase9.5 Stage A] Running E02 acquisition probes, permutations & E03 sensitivity...", flush=True)
    probe_df, sens_df = run_e02_and_e03_probes_and_sensitivity(dataset, n_perm=n_perm, seed=seed)
    _write_csv(probe_df, out_dir / "acquisition_probe_results.csv")
    _write_csv(sens_df, out_dir / "site_sensitivity_analysis.csv")
    stage_a_sec = round(time.perf_counter() - t_a0, 2)
    _update_execution_state(
        out_dir,
        "STAGE_A",
        {"status": "COMPLETED", "elapsed_sec": stage_a_sec, "n_patients": 155, "heldout_accessed": False},
    )
    print(f"[Phase9.5 Stage A] DONE in {stage_a_sec}s.", flush=True)

    print("[Phase9.5 Stage B] Running 8 classical ML families across C01 feature sets...", flush=True)
    t_b0 = time.perf_counter()
    cl_sum_df, cl_oof_df = run_stage_b_classical_baselines(
        dataset, ece_bins=ece_bins, n_boot=n_boot, seed=seed
    )
    _write_csv(cl_sum_df, out_dir / "classical_baselines.csv")
    _write_csv(cl_oof_df, out_dir / "classical_oof_predictions.csv")
    stage_b_sec = round(time.perf_counter() - t_b0, 2)
    _update_execution_state(
        out_dir,
        "STAGE_B",
        {"status": "COMPLETED", "elapsed_sec": stage_b_sec, "models_evaluated": len(cl_sum_df)},
    )
    print(f"[Phase9.5 Stage B] DONE in {stage_b_sec}s. Total Stage A+B: {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
