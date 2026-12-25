# Project Plan

**Provisional Title:** Reliability-Aware Parameter-Efficient Adaptation of 3D MRI Foundation Models under Limited Labels and Domain Shifts  
**Primary Foundation Model:** Triad (*Wang et al., Medical Image Analysis 2026*, DOI: `10.1016/j.media.2026.103992`)

## Phases & Milestones

| Phase | Scope | Status | Primary Deliverables |
|---|---|---|---|
| Phase 0 | Workspace, hardware, Python `.venv`, dependencies audit | COMPLETED AND VERIFIED | `ENVIRONMENT_AUDIT.md`, `requirements.txt`, `.gitignore`, `README.md`, `PROJECT_PLAN.md` |
| Phase 1 | Triad 2026 paper, architecture, repo, checkpoints, limitations | IN PROGRESS | `ORIGINAL_PAPER_ANALYSIS.md`, `ORIGINAL_ARCHITECTURE.md`, `REPOSITORY_AUDIT.md`, `CHECKPOINT_COMPARISON.md`, `ORIGINAL_LIMITATIONS.md` |
| Phase 2 | 2025–2026 literature review, gap analysis, novelty verification | IN PROGRESS | `LITERATURE_REVIEW.md`, `RELATED_WORK_MATRIX.csv`, `VERIFIED_REFERENCES.bib`, `RESEARCH_GAP_ANALYSIS.md`, `NOVELTY_VERIFICATION.md`, `FINAL_RESEARCH_QUESTION.md` |
| Phase 3 | Dataset feasibility, license/overlap audit, representative loading | IN PROGRESS | `DATASET_FEASIBILITY_REPORT.md`, `DATASET_COMPARISON.csv`, `DATA_LICENSE_REPORT.md`, `PRETRAINING_OVERLAP_AUDIT.md`, `DATASET_SELECTION_DECISION.md`, `DATA_MANIFEST.csv`, `DATASET_DOWNLOAD_SCRIPT.py` |
| Phase 4 | Official checkpoint & real-MRI smoke tests, GO/NO-GO gate | PENDING | `FEASIBILITY_REPORT.md`, `SMOKE_TEST_RESULTS.json`, `GPU_BENCHMARK.csv`, `CHECKPOINT_VALIDATION.json`, `Kaggle_Smoke_Test.ipynb`, `GO_NO_GO_DECISION.md`, `INITIAL_RESEARCH_FEASIBILITY_AND_ACCEPTANCE_REPORT.md` |
| Phase 5 | Final methodology & experimental protocol | NOT STARTED | `PROPOSED_METHODOLOGY.md`, `ARCHITECTURE_DIAGRAM.svg`, `EXPERIMENTAL_PROTOCOL.md`, `COMPUTATIONAL_BUDGET.md` |
| Phase 6–8 | Modular PyTorch implementation, baselines, evaluation & stats | NOT STARTED | `src/`, `configs/`, `scripts/`, `tests/`, `results/` |
| Phase 9–10 | Kaggle notebooks & research integrity QA audit | NOT STARTED | `notebooks/00..07`, `KAGGLE_*.md`, `DATA_LEAKAGE_AUDIT.md`, `IMPLEMENTATION_AUDIT.md`, `TEST_REPORT.md`, `REPRODUCIBILITY_REPORT.md`, `SCIENTIFIC_INTEGRITY_CHECKLIST.md` |
| Phase 11–13 | Publication figures/tables & complete manuscript | NOT STARTED | `figures/`, `manuscript/MANUSCRIPT_DRAFT.md`, `MANUSCRIPT_TABLES.xlsx`, `REFERENCES.bib`, `SUPPLEMENTARY_MATERIALS.md`, `JOURNAL_SELECTION_REPORT.md` |
