"""Build and execute notebooks/Team17_Triad_Phase_09_7.ipynb cleanly (zero patient IDs)."""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CELLS = [
    (
        "markdown",
        "# Triad-Reliability-AI — Phase 9.7: Final Remediation & Protocol Freeze (`v3.1`)\n"
        "**Project 25 | Team 17** | Strictly `DEV_SEEN_POOL` (`N=155`); **Phase 10 NOT executed.**  \n"
        "Zero patient identifiers appear in this notebook or its outputs.",
    ),
    (
        "code",
        "import json\n"
        "from pathlib import Path\n"
        "import pandas as pd\n"
        "ROOT = Path.cwd()\n"
        "if not (ROOT / 'FINAL_COHORT_MANIFEST.csv').is_file(): ROOT = ROOT.parent\n"
        "RES = ROOT / 'results' / 'phase_09_7'\n"
        "exp = pd.read_csv(RES / 'historical_exposure_audit.csv')\n"
        "print('=== HISTORICAL HELD-OUT EXPOSURE AUDIT ===')\n"
        "print(exp[['partition','expected_patients','untouched_pixel_manifest_n','untouched_strict_no_header_n','feature_extraction_executed','model_inference_executed','metric_computation_executed']].to_string(index=False))",
    ),
    (
        "code",
        "ab = pd.read_csv(RES / 'matched_8way_roi_ablation.csv')\n"
        "print('=== CONTROLLED 8-WAY MATCHED ROI ABLATION (IDENTICAL FROZEN CV) ===')\n"
        "print(ab[['model_id','dim','bacc_cal','fold_std','auroc_cal','nll_cal','ece_15_cal','C1_3class_bacc','C2_bin_bacc','C3_dcm_sens']].to_string(index=False))\n"
        "fact = pd.read_csv(RES / 'factorial_roi_effects.csv')\n"
        "print('\\n=== FACTORIAL PAIRED EFFECTS (BOOT 95% CI + EXACT MCNEMAR + WILCOXON NLL) ===')\n"
        "print(fact.to_string(index=False))",
    ),
    (
        "code",
        "geom = pd.read_csv(RES / 'geometry_and_padding_sensitivity.csv')\n"
        "print('=== GEOMETRY & PADDING CONFOUNDING ===')\n"
        "print(geom.to_string(index=False))\n"
        "print('\\n=== PADDING-MASK AGGREGATION SENSITIVITY ===')\n"
        "print((RES / 'padding_mask_sensitivity.json').read_text(encoding='utf-8'))",
    ),
    (
        "code",
        "man = json.loads((RES / 'serialized_models_manifest.json').read_text(encoding='utf-8'))\n"
        "print(f'=== SERIALIZED MODEL BUNDLES ({len(man)} entries) ===')\n"
        "for e in man:\n"
        "    print(f\"  {e['bundle_name']:44s} | parity={e['reload_parity_pass']} | sha={e.get('sha256','12_files')[:16]}\")\n"
        "dr = json.loads((RES / 'phase10_dry_run_report.json').read_text(encoding='utf-8'))\n"
        "print('\\n=== PHASE 10 DRY RUN VERIFICATION ===')\n"
        "print(json.dumps(dr, indent=2))",
    ),
    (
        "code",
        "p31 = json.loads((RES / 'phase10_frozen_protocol_v3_1.json').read_text(encoding='utf-8'))\n"
        "print('Protocol:', p31['protocol_version'])\n"
        "print('Executed:', p31['phase10_executed'], '| Guard flag:', p31['execution_guard_flag'])\n"
        "print('Readiness:', p31['readiness_decision'])",
    ),
]


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"}
    ns: dict[str, object] = {}
    ec = 0
    for ctype, src in CELLS:
        if ctype == "markdown":
            nb.cells.append(nbf.v4.new_markdown_cell(src))
        else:
            ec += 1
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f"<cell-{ec}>", "exec"), ns)
            cell = nbf.v4.new_code_cell(src, execution_count=ec)
            if buf.getvalue():
                cell.outputs = [nbf.v4.new_output(output_type="stream", name="stdout", text=buf.getvalue())]
            nb.cells.append(cell)
    dst = PROJECT_ROOT / "notebooks/Team17_Triad_Phase_09_7.ipynb"
    with open(dst, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"[Notebook] Executed {ec} code cells -> {dst}")


if __name__ == "__main__":
    main()
