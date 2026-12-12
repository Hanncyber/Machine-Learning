"""Compare original, PCA, and LDA representations for every Phase 3 classifier.

All preprocessing and dimensionality reduction are fitted within each outer
training fold. The final test set is not used. Results use Tier A (strict
booking-creation features) and grouped 3-fold CV for a practical full-model
comparison. Re-run finalists with 5-fold CV before making a final decision.

Run from the repository root:
    python experiments/classification_improvement/src/run_phase4_pca_lda_all_models.py
"""

import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore")

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from config import RANDOM_SEED, RESULTS_DIR
from data_loader import load_baseline_classification_df, load_cleaned_with_company
from evaluation import evaluate_cv_oof
from features import build_feature_table
from preprocessing import build_preprocessor
from run_phase3_models import get_model_specs
from splits import get_baseline_group_split, get_cv_splits

N_SPLITS = 3


def build_variant(preprocessor, classifier, method):
    """Build a fold-fitted representation/model pipeline."""
    steps = [("preprocessor", preprocessor)]
    if method in {"PCA", "LDA"}:
        # PCA and LDA use Euclidean/within-class covariance geometry, so scale
        # the complete dense encoded feature matrix before projecting it.
        steps.append(("projection_scaler", StandardScaler()))
        if method == "PCA":
            steps.append(("reducer", PCA(n_components=0.95, random_state=RANDOM_SEED)))
        else:
            steps.append(("reducer", LinearDiscriminantAnalysis(n_components=1)))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def main():
    out_dir = RESULTS_DIR / "pca_lda_all_models"
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline = load_baseline_classification_df()
    train_idx, _, groups = get_baseline_group_split(baseline)
    cleaned = load_cleaned_with_company()
    X_all, num_cols, high_cols, low_cols = build_feature_table(
        cleaned,
        tier="tier_a",
        include_deposit=True,
        include_arrival_days=True,
        include_engineered=True,
    )
    X_train = X_all.iloc[train_idx].reset_index(drop=True)
    y_train = cleaned["IsCanceled"].iloc[train_idx].reset_index(drop=True)
    groups_train = groups.iloc[train_idx].reset_index(drop=True)
    cv = get_cv_splits(X_train, y_train, groups_train, n_splits=N_SPLITS)

    rows = []
    for exp_id, name, encoding, scaling, classifier, params in get_model_specs():
        for method in ("Original", "PCA", "LDA"):
            preprocessor = build_preprocessor(
                num_cols=num_cols,
                high_card_cols=high_cols,
                low_card_cols=low_cols,
                encoding=encoding,
                scaling=scaling,
                min_frequency=10,
            )
            model = build_variant(preprocessor, classifier, method)
            metrics = evaluate_cv_oof(model, X_train, y_train, cv)
            row = {
                "Experiment ID": exp_id,
                "Model": name,
                "Representation": method,
                "PCA variance target": 0.95 if method == "PCA" else "",
                "LDA components": 1 if method == "LDA" else "",
                "CV ROC-AUC": metrics["CV ROC-AUC"],
                "CV ROC-AUC std": metrics["CV ROC-AUC std"],
                "CV PR-AUC": metrics["CV PR-AUC"],
                "CV Accuracy": metrics["CV Accuracy"],
                "CV F1-score": metrics["CV F1-score"],
                "Mean fit time (s)": metrics["Training time (s)"],
                "Classifier parameters": params,
            }
            rows.append(row)
            pd.DataFrame(rows).to_csv(out_dir / "pca_lda_all_models.csv", index=False)
            print(
                f"{name:22s} | {method:8s} | ROC-AUC={row['CV ROC-AUC']:.4f} "
                f"(+/-{row['CV ROC-AUC std']:.4f}) | PR-AUC={row['CV PR-AUC']:.4f} "
                f"| F1={row['CV F1-score']:.4f}",
                flush=True,
            )

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "pca_lda_all_models.csv", index=False)

    wide = results.pivot(index="Model", columns="Representation", values="CV ROC-AUC")
    wide["PCA delta vs original"] = wide["PCA"] - wide["Original"]
    wide["LDA delta vs original"] = wide["LDA"] - wide["Original"]
    wide["Best representation"] = wide[["Original", "PCA", "LDA"]].idxmax(axis=1)
    wide["Best ROC-AUC"] = wide[["Original", "PCA", "LDA"]].max(axis=1)
    wide.sort_values("Best ROC-AUC", ascending=False).to_csv(
        out_dir / "pca_lda_differences.csv"
    )

    print("\nROC-AUC change relative to original representation:")
    print(wide[["Original", "PCA", "PCA delta vs original", "LDA", "LDA delta vs original", "Best representation"]].round(4).to_string())
    print(f"\nSaved full results and differences to: {out_dir}")


if __name__ == "__main__":
    main()
