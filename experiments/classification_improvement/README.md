# Classification Improvement Experimental Workspace

This directory is a **completely isolated experimental workspace** for auditing and improving the Hotel Booking Cancellation (`IsCanceled`) classification pipeline without modifying any original project files.

## Rules & Guarantees
- **Read-only inputs:** Reads `data/processed/H2_cleaned.csv`, `data/processed/H2_classification.csv`, and `data/raw/H2.csv` (for recovering `Company` only) without modifying them.
- **Zero leakage:** All imputers, encoders, scalers, feature selectors, PCA/LDA, and ensemble weights are fitted strictly on training folds inside `sklearn.pipeline.Pipeline`.
- **Untouched test set:** The 20% test set (identical to the original `StratifiedGroupKFold` split) is held out for final evaluation only. A secondary **chronological holdout** (`>= 2017-04-01`) tests real-world future generalization.
- **Reproducibility:** Fixed `RANDOM_SEED = 42`; all configurations, metrics, and timing results are saved to `results/` and `logs/`.

## Directory Structure
- `audit/` — Complete pipeline audit, feature KEEP/DROP/TRANSFORM/INVESTIGATE table, and leakage audit.
- `src/` — Modular, reproducible Python scripts for each experimental phase.
- `results/` — CSV comparison tables and JSON reports per phase.
- `models/` — Saved experimental model pipelines (if persisted).
- `logs/` — Execution logs.
- `checklist.md` — Phased experimental checklist tracking progress.

## Running Experiments
From the repository root:
```powershell
python experiments/classification_improvement/src/run_phase1_baseline.py
python experiments/classification_improvement/src/run_phase2_preprocessing.py
python experiments/classification_improvement/src/run_phase3_models.py
python experiments/classification_improvement/src/run_phase4_selection_dr.py
python experiments/classification_improvement/src/run_phase5_optimization.py
python experiments/classification_improvement/src/run_phase6_ensembles.py
```

### Compare PCA and LDA Across All Models

Run `python experiments/classification_improvement/src/run_phase4_pca_lda_all_models.py` to compare the original feature representation, PCA (95% explained variance), and one-component LDA for all nine Phase 3 classifiers. It uses Tier A features and grouped 3-fold CV; all encoders and reducers are fitted within each training fold, and the final test set is not used. The run writes per-configuration metrics to `results/pca_lda_all_models/pca_lda_all_models.csv` and ROC-AUC differences to `results/pca_lda_all_models/pca_lda_differences.csv`. Re-run promising candidates with 5-fold CV before making a final choice.
