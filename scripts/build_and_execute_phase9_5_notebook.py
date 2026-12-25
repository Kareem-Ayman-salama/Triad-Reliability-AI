"""Build and genuinely execute every code cell of notebooks/Team17_Triad_Phase_09_5.ipynb."""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


CELLS = [
    (
        "markdown",
        "# Triad-Reliability-AI — Phase 9.5: Scientific Validation, Confounding Audit & Model Improvement\n"
        "**Project 25 | Team 17**  \n"
        "**Scope:** Strictly `DEV_SEEN_POOL` (`155` patients / `310` ED+ES volumes / `4` frozen outer folds `[39,39,39,38]`).  \n"
        "**Held-Out Safeguard:** `TEST_SEEN`, `TEST_UNSEEN_VENDOR`, `EXT_ACDC_CORE`, `OOD_NOVEL_PATH`, and `EXCLUDED` remain 100% LOCKED (zero access).  \n"
        "**Authoring Disclosure:** AI-assisted implementation and execution authorized by the researcher.",
    ),
    (
        "code",
        "import json\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "from src.data.manifest import compute_file_sha256\n\n"
        "ROOT = Path.cwd()\n"
        "if not (ROOT / 'FINAL_COHORT_MANIFEST.csv').is_file():\n"
        "    ROOT = ROOT.parent\n"
        "RES = ROOT / 'results' / 'phase_09_5'\n\n"
        "manifest_sha = compute_file_sha256(ROOT / 'FINAL_COHORT_MANIFEST.csv')\n"
        "cache_sha = compute_file_sha256(ROOT / 'data/processed/phase7_c01_dev_cache/dev_seen_pool_c01_features.npz')\n"
        "print('Manifest SHA-256:', manifest_sha)\n"
        "print('C01 Cache SHA-256:', cache_sha)\n"
        "assert manifest_sha == '6651b514efbd2a2383c90b56fd10a10a85623f8ee31b4930a59ef297c558b9bc'\n"
        "assert cache_sha == '700a9ce6f83986da06d87ab749133fefea9fddc2cdce8690c321a4adaf48468b'\n"
        "print('Integrity verified: 100% match with frozen Phase 7 hashes.')",
    ),
    (
        "markdown",
        "## Stage A — Site-Label Confounding Audit (E01–E03)\n"
        "Inspect exact contingency statistics, zero-pixel metadata baselines (`M01–M06`), acquisition site/vendor probes, pathology-controlled site probes, within-center permutation controls, and generalization sensitivity (`Within-Center`, `LOCO`).",
    ),
    (
        "code",
        "site_dist = pd.read_csv(RES / 'site_label_distribution.csv')\n"
        "meta_df = pd.read_csv(RES / 'metadata_baselines.csv')\n"
        "probes_df = pd.read_csv(RES / 'acquisition_probe_results.csv')\n"
        "sens_df = pd.read_csv(RES / 'site_sensitivity_analysis.csv')\n\n"
        "print('--- Site-Label Contingency ---')\n"
        "print(site_dist[['variable','group','n_NOR','n_DCM','n_HCM','n_total','cramers_v','asymptotic_p_value']].to_string(index=False))\n"
        "print('\\n--- E01 Metadata-Only Baselines (Zero Pixels) ---')\n"
        "print(meta_df[['model_id','balanced_accuracy','bacc_ci_low','bacc_ci_high','macro_f1','macro_auroc','ece']].to_string(index=False))\n"
        "print('\\n--- E02 Acquisition Probes & Permutation Controls ---')\n"
        "print(probes_df[['experiment','target','subset','balanced_accuracy','auroc']].to_string(index=False))\n"
        "print('\\n--- E03 Generalization Sensitivity (C01) ---')\n"
        "print(sens_df[['analysis','n_eval','balanced_accuracy','macro_f1','auroc']].to_string(index=False))",
    ),
    (
        "markdown",
        "## Stage B — Classical ML Baselines on Cached C01 Features\n"
        "8 classical ML families (`L2 LogReg`, `ElasticNet`, `Linear SVM`, `RBF SVM`, `Ridge`, `PCA+LogReg`, `PCA+RBF SVM`, `Shrinkage LDA`) across `ed_1488`, `es_1488`, `ed_es_2976`, and `paired_4464` with train-only scaling/PCA and inner-OOF `R01` calibration.",
    ),
    (
        "code",
        "cl_df = pd.read_csv(RES / 'classical_baselines.csv')\n"
        "top_cl = cl_df.sort_values('balanced_accuracy', ascending=False).head(10)\n"
        "print(top_cl[['model_id','balanced_accuracy','macro_f1','macro_auroc','nll_cal','ece_cal','train_sec']].to_string(index=False))",
    ),
    (
        "markdown",
        "## Stage C — Image Representation Improvement (C01 vs C02 vs C04 vs C05)\n"
        "Evaluate mask-free 4D cine-motion cardiac ROI (`C04`: `160 mm / 64^3 = 2.5 mm`), higher-resolution `C02` (`96^3 / 256 mm`), and multi-statistic spatial pooling (`C05a–d`), plus independent post-hoc cardiac ROI coverage audit and `C05b` confounding-free verification.",
    ),
    (
        "code",
        "sc_meta = json.loads((RES / 'stage_c_metadata.json').read_text(encoding='utf-8'))\n"
        "sc_df = pd.read_csv(RES / 'preprocessing_comparison.csv')\n"
        "c05_audit = pd.read_csv(RES / 'c05b_confounding_audit.csv')\n\n"
        "print('--- Post-Hoc Cardiac ROI Coverage Audit (155/155 DEV Patients) ---')\n"
        "print(json.dumps(sc_meta['c04_roi_audit_summary'], indent=2))\n"
        "print('\\n--- Fixed-Classifier Representation Comparison ---')\n"
        "print(sc_df[['representation_id','classifier','feature_dim','balanced_accuracy','macro_f1','macro_auroc','nll_cal','f1_NOR']].to_string(index=False))\n"
        "print('\\n--- C05b Biological vs Confounding Verification ---')\n"
        "print(c05_audit.to_string(index=False))",
    ),
    (
        "markdown",
        "## Stage D — Clinical Feature Reference (Oracle GT — NOT Deployable)\n"
        "Quantifies true intrinsic physiological separability from manual `DEV_SEEN_POOL` GT masks (`14` volumetric/morphometric markers) to separate biological separability from Triad representation quality.",
    ),
    (
        "code",
        "clin_df = pd.read_csv(RES / 'clinical_baselines.csv')\n"
        "clin_sens = pd.read_csv(RES / 'oracle_gt_clinical_sensitivity.csv')\n"
        "clin_audit = json.loads((RES / 'stage_d_clinical_audit.json').read_text(encoding='utf-8'))\n"
        "print('Condition 1 Audit:', clin_audit['condition_1_status'])\n"
        "print('\\n--- Condition 2: ORACLE_GT_CLINICAL_REFERENCE (NOT DEPLOYABLE) ---')\n"
        "print(clin_df[['model_id','balanced_accuracy','macro_f1','macro_auroc','ece_uncal','ece_cal']].to_string(index=False))\n"
        "print('\\n--- Oracle Sensitivity (Within-Center & LOCO) ---')\n"
        "print(clin_sens.to_string(index=False))",
    ),
    (
        "markdown",
        "## Stages E, F & H — Controlled Models (P02, P03), Fair Calibration, Selective Prediction & Paired Statistics\n"
        "Compares `P02` & `P03` against `<1%` capacity-matched MLPs, evaluates fair inner-OOF `R01` calibration (`ECE-5/10/15/20`, `Adaptive ECE-15`, `NLL`, `Brier`), selective prediction (`AURC`, `E-AURC`, risk-coverage), and `10,000`-resample Holm-Bonferroni paired tests.",
    ),
    (
        "code",
        "se_df = pd.read_csv(RES / 'model_comparison.csv')\n"
        "cal_df = pd.read_csv(RES / 'calibration_results.csv')\n"
        "sel_df = pd.read_csv(RES / 'selective_prediction.csv')\n"
        "stat_df = pd.read_csv(RES / 'statistical_comparisons.csv')\n\n"
        "print('--- Stage E Controlled Models ---')\n"
        "print(se_df[['model_id','trainable_params','mean_seed_bacc','ens_balanced_accuracy','within_center1_bacc','ens_ece_uncal','ens_ece_cal']].to_string(index=False))\n"
        "print('\\n--- Stage F Fair R01-Calibrated Reliability Summary ---')\n"
        "print(cal_df[cal_df['calibration_state']=='calibrated_R01'][['model_id','balanced_accuracy','macro_auroc','nll','ece_15','adaptive_ece_15']].to_string(index=False))\n"
        "print('\\n--- Stage F Selective Prediction AURC (Calibrated MSP, 100% & 70% Coverage) ---')\n"
        "sub_sel = sel_df[(sel_df['calibration_state']=='calibrated_R01') & (sel_df['score_mode']=='msp') & (sel_df['target_coverage'].isin([1.0, 0.7]))]\n"
        "print(sub_sel[['model_id','target_coverage','aurc','e_aurc','selective_risk','selective_bacc']].to_string(index=False))\n"
        "print('\\n--- Stage H Paired Bootstrap Comparisons (10,000 Resamples, Holm-Adjusted) ---')\n"
        "print(stat_df[['comparison_id','delta_bacc','delta_bacc_ci_low','delta_bacc_ci_high','p_bacc_raw','p_bacc_holm','delta_nll','p_nll_holm']].to_string(index=False))",
    ),
    (
        "markdown",
        "## Frozen Phase 10 Protocol Verification\n"
        "Confirms held-out partitions were never accessed during Phase 9.5 and displays the frozen Phase 10 evaluation specification.",
    ),
    (
        "code",
        "proto = json.loads((RES / 'phase10_frozen_protocol.json').read_text(encoding='utf-8'))\n"
        "print('Protocol version:', proto['protocol_version'])\n"
        "print('Held-out executed in Phase 9.5:', proto['held_out_executed_in_phase9_5'])\n"
        "print('Readiness decision:', proto['readiness_decision'])\n"
        "print('Locked Phase 10 candidates:', [c['model_id'] for c in proto['locked_candidate_models_for_phase10']])\n"
        "figs = sorted(p.name for p in (ROOT / 'figures' / 'phase_09_5').glob('*'))\n"
        "print(f'Generated publication figures ({len(figs)} files):', figs)",
    ),
]


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    }
    ns: dict[str, object] = {}
    exec_count = 0
    for ctype, src in CELLS:
        if ctype == "markdown":
            nb.cells.append(nbf.v4.new_markdown_cell(src))
        else:
            exec_count += 1
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f"<cell-{exec_count}>", "exec"), ns)
            out_text = buf.getvalue()
            cell = nbf.v4.new_code_cell(src, execution_count=exec_count)
            if out_text:
                cell.outputs = [nbf.v4.new_output(output_type="stream", name="stdout", text=out_text)]
            nb.cells.append(cell)

    out_path = PROJECT_ROOT / "notebooks" / "Team17_Triad_Phase_09_5.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"[Notebook] Built and executed {exec_count} code cells cleanly -> {out_path}")


if __name__ == "__main__":
    main()
