"""Build and execute reproducible notebooks/Team17_Triad_Phase_10.ipynb in-process (zero external kernel deps)."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "Team17_Triad_Phase_10.ipynb"


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _exec_code(code: str, ns: dict, exec_count: int) -> dict:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        exec(compile(code, f"<phase10_cell_{exec_count}>", "exec"), ns)
    out = buf.getvalue()
    outputs = []
    if out:
        outputs.append({"name": "stdout", "output_type": "stream", "text": out.splitlines(keepends=True)})
    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs,
        "source": code.splitlines(keepends=True),
    }


def main() -> None:
    ns: dict = {}
    code_cells = [
        (
            "import json\n"
            "from pathlib import Path\n"
            "import pandas as pd\n\n"
            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "RES10 = ROOT / 'results' / 'phase_10'\n"
            "exec_sum = json.loads((RES10 / 'execution_summary.json').read_text(encoding='utf-8'))\n"
            "proto_int = json.loads((RES10 / 'protocol_integrity.json').read_text(encoding='utf-8'))\n"
            "print('Protocol version:', exec_sum['protocol_version'])\n"
            "print('Held-out patients evaluated:', exec_sum['total_heldout_patients_evaluated'], exec_sum['partition_counts'])\n"
            "print('Models evaluated:', exec_sum['n_locked_models_evaluated'])\n"
            "print('Retraining performed:', exec_sum['retraining_performed'], '| Test tuning:', exec_sum['test_set_calibration_or_threshold_tuning'])\n"
            "print('Manifest SHA-256:', proto_int['manifest_sha256'])\n"
            "print('Backbone SHA-256:', proto_int['backbone_sha256'])\n"
        ),
        (
            "comp = pd.read_csv(RES10 / 'model_comparison.csv')\n"
            "print('=== DEV vs HELD-OUT EXTERNAL GENERALIZATION (CALIBRATED R01) ===')\n"
            "print(comp[['model_id', 'dev_bacc', 'ts_bacc', 'uv_bacc', 'acdc_bacc', 'ts_auroc', 'uv_auroc', 'acdc_auroc', 'acdc_nll']].to_string(index=False))\n"
        ),
        (
            "stat = pd.read_csv(RES10 / 'paired_statistical_results.csv')\n"
            "print('=== CONFIRMATORY HYPOTHESIS FAMILY (P01 vs B05) ===')\n"
            "conf = stat[stat['hypothesis_family'] == 'CONFIRMATORY']\n"
            "print(conf[['cohort', 'contrast_id', 'delta_bacc', 'bacc_ci95_low', 'bacc_ci95_high', 'mcnemar_binary_correctness_p', 'holm_mcnemar_p_within_family', 'delta_nll', 'wilcoxon_nll_p', 'holm_wilcoxon_nll_p_within_family']].to_string(index=False))\n\n"
            "print('\\n=== KEY EXPLORATORY CONTRASTS (EXT_ACDC_CORE & TEST_UNSEEN_VENDOR) ===')\n"
            "exp = stat[(stat['hypothesis_family'] == 'EXPLORATORY') & (stat['cohort'].isin(['TEST_UNSEEN_VENDOR', 'EXT_ACDC_CORE']))]\n"
            "print(exp[['cohort', 'contrast_id', 'delta_bacc', 'bacc_ci95_low', 'bacc_ci95_high', 'delta_nll', 'wilcoxon_nll_p']].head(16).to_string(index=False))\n"
        ),
        (
            "ood = pd.read_csv(RES10 / 'ood_results.csv')\n"
            "sub_ood = ood[(ood['score_method'] == 'predictive_entropy') & (ood['pair_id'].isin(['ACDC_CORE_90_vs_ACDC_OOD_60', 'MNMS_ALL_ID_103_vs_MNMS_OOD_62']))]\n"
            "print('=== SOURCE-MATCHED OOD DETECTION (PREDICTIVE ENTROPY) ===')\n"
            "print(sub_ood[['pair_id', 'model_id', 'ood_auroc', 'aupr_out', 'fpr95', 'id_coverage_at_dev_q20', 'ood_rejection_at_dev_q20']].to_string(index=False))\n"
        ),
        (
            "exp_s = pd.read_csv(RES10 / 'exposure_sensitivity.csv')\n"
            "top_m = ['B05_Phase8_12ckpts', 'P01_Phase9_12ckpts', 'C04_ROI_STD_4464__FrozenCV_L2_LogReg', 'C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg', 'A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg', 'A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg']\n"
            "print('=== HISTORICAL EXPOSURE & DEDUP SENSITIVITY ===')\n"
            "print(exp_s[exp_s['model_id'].isin(top_m)][['cohort', 'slice_name', 'model_id', 'n_patients', 'balanced_accuracy', 'macro_auroc', 'nll']].to_string(index=False))\n\n"
            "fail = pd.read_csv(RES10 / 'failure_accounting.csv')\n"
            "print('\\n=== FAILURE ACCOUNTING ===')\n"
            "print(fail.to_string(index=False))\n"
        ),
    ]

    cells = [
        _md(
            "# Triad-Reliability-AI — Phase 10 Locked External Validation\n\n"
            "**Project 25 | Team 17 | Protocol v3.1 (`--execute-locked-phase10`)**\n\n"
            "Reproducible verification notebook loading all frozen aggregate Phase 10 results, "
            "protocol integrity records, source-matched OOD evaluations, and paired statistical comparisons "
            "(zero raw patient identifiers displayed)."
        )
    ]
    for i, code in enumerate(code_cells, start=1):
        cells.append(_exec_code(code, ns, i))

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    NB_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"[Notebook] Executed {len(code_cells)} code cells -> {NB_PATH}", flush=True)


if __name__ == "__main__":
    main()
