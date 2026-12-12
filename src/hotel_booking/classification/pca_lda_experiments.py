"""
Improved PCA & LDA Experiments for Every Tuned Model (Separate vs. Joined).

Why naive PCA/LDA replacement worsened models:
  Replacing all features with PCA or LDA throws away clean axis-aligned splits
  (like LeadTime, ADR, TotalOfSpecialRequests) and rare high-signal categories.

This upgraded experiment compares BOTH:
  - Separate (Replacement):
      1. None (Original)
      2. PCA Only (95% variance)
      3. LDA Only (1 component)
      4. OHE-Only PCA (20 comps on categoricals, keeping numericals/binaries untouched)
  - Joined (Feature Augmentation — keeps Original features + appends DR features):
      5. Joined: Original + PCA (10 comps)
      6. Joined: Original + Out-of-Fold LDA (1 comp)
      7. Joined: Original + PCA (10) + Out-of-Fold LDA (1)

OutOfFoldLDA computes internal 5-fold out-of-fold LDA projections during training so
downstream tree models (HGB / RF) cannot overfit to in-sample LDA scores.

Run from project root:
    python src/hotel_booking/classification/pca_lda_experiments.py
or choose a specific model/mode:
    python src/hotel_booking/classification/pca_lda_experiments.py --model rf --mode joined
    python src/hotel_booking/classification/pca_lda_experiments.py --model all --mode all
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate
from sklearn.pipeline import FeatureUnion, Pipeline

from hotel_booking.classification.data_split import split_data
from hotel_booking.classification.hgb_tuned import build_final_hgb
from hotel_booking.classification.lr_tuned import build_tuned_lr
from hotel_booking.classification.models import HGB_FEATURES, LR_FEATURES, RF_FEATURES
from hotel_booking.classification.preprocessing import (
    ADDITIONAL_FEATURES,
    MakeClassificationCSV,
)
from hotel_booking.classification.rf_tuned import build_final_rf


# ==================== CONFIGURATION ====================

OUTPUT_DIR = ROOT / "outputs/results/pca_lda_experiments"
BEST_LR_JSON = ROOT / "outputs/results/lr_optuna_14_features/best_lr_parameters.json"
N_SPLITS = 3
RANDOM_STATE = 42
MAX_ALLOWED_GAP_PP = 2.0  # matches your overfitting_analysis.py threshold

SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


# ==================== LEAK-FREE OUT-OF-FOLD LDA ====================

class OutOfFoldLDA(BaseEstimator, TransformerMixin):
    """
    Leak-free out-of-fold LDA transformer (same idea as sklearn's TargetEncoder).
    - During fit_transform(X_train, y_train): generates honest out-of-fold LDA scores
      so trees (RF / HGB) do NOT overfit to in-sample LDA predictions.
    - During transform(X_val / X_test): uses the LDA fitted on the full training fold.
    """

    def __init__(self, n_splits=5, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y):
        self.full_lda_ = LinearDiscriminantAnalysis(n_components=1, solver="svd")
        self.full_lda_.fit(np.asarray(X), np.asarray(y))
        return self

    def fit_transform(self, X, y):
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        oof = np.zeros((len(X_arr), 1), dtype=float)
        cv = StratifiedKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )
        for tr_idx, va_idx in cv.split(X_arr, y_arr):
            lda = LinearDiscriminantAnalysis(n_components=1, solver="svd")
            lda.fit(X_arr[tr_idx], y_arr[tr_idx])
            oof[va_idx] = lda.transform(X_arr[va_idx])
        self.fit(X_arr, y_arr)
        return oof

    def transform(self, X):
        return self.full_lda_.transform(np.asarray(X))


# ==================== REUSABLE TUNED & AUGMENTED BUILDERS ====================

def build_final_lr():
    params = {
        "C": 0.4011159336239931,
        "solver": "liblinear",
        "penalty": "l2",
        "l1_ratio": None,
    }
    if BEST_LR_JSON.exists():
        data = json.loads(BEST_LR_JSON.read_text(encoding="utf-8"))
        params = {
            "C": data["C"],
            "solver": data["solver"],
            "penalty": data["penalty"],
            "l1_ratio": data.get("l1_ratio"),
        }
    return build_tuned_lr(selected_features=LR_FEATURES, params=params)


def build_rf_joined_oof_lda():
    """Improved RF Tuned: Original 16 features + 1 leak-free Out-of-Fold LDA feature (gap < 2pp)."""
    base = build_final_rf()
    return Pipeline([
        ("preprocessor", clone(base.named_steps["preprocessor"])),
        (
            "dr",
            FeatureUnion([
                ("orig", "passthrough"),
                ("oof_lda", OutOfFoldLDA(n_splits=5, random_state=RANDOM_STATE)),
            ]),
        ),
        ("classifier", clone(base.named_steps["classifier"])),
    ])


def build_rf_joined_pca_and_oof_lda():
    """Highest-AUC RF Tuned: Original 16 features + PCA(10) + Out-of-Fold LDA(1)."""
    base = build_final_rf()
    return Pipeline([
        ("preprocessor", clone(base.named_steps["preprocessor"])),
        (
            "dr",
            FeatureUnion([
                ("orig", "passthrough"),
                ("pca", PCA(n_components=10, random_state=RANDOM_STATE)),
                ("oof_lda", OutOfFoldLDA(n_splits=5, random_state=RANDOM_STATE)),
            ]),
        ),
        ("classifier", clone(base.named_steps["classifier"])),
    ])


def build_ohe_only_pca_preprocessor(orig_pre, n_components=20):
    """Keep numerical & binary columns untouched; apply PCA only to sparse OHE categoricals."""
    transformers = []
    for name, trans, cols in orig_pre.transformers:
        if name == "categorical":
            transformers.append((
                "categorical_pca",
                Pipeline([
                    ("ohe", clone(trans)),
                    ("pca", PCA(n_components=n_components, random_state=RANDOM_STATE)),
                ]),
                cols,
            ))
        else:
            t_copy = trans if isinstance(trans, str) else clone(trans)
            transformers.append((name, t_copy, cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_variants(base_pipeline, mode="all"):
    """Build Separate (replacement) and/or Joined (augmented) DR pipelines."""
    pre = base_pipeline.named_steps["preprocessor"]
    clf = base_pipeline.named_steps["classifier"]

    variants = {
        "None (Original)": (
            "Baseline",
            Pipeline([("preprocessor", clone(pre)), ("classifier", clone(clf))]),
        )
    }

    if mode in ("separate", "all"):
        variants["Sep: PCA Only (95%)"] = (
            "Separate",
            Pipeline([
                ("preprocessor", clone(pre)),
                ("dr", PCA(n_components=0.95, random_state=RANDOM_STATE)),
                ("classifier", clone(clf)),
            ]),
        )
        variants["Sep: LDA Only (1)"] = (
            "Separate",
            Pipeline([
                ("preprocessor", clone(pre)),
                ("dr", LinearDiscriminantAnalysis(n_components=1)),
                ("classifier", clone(clf)),
            ]),
        )
        variants["Sep: OHE-Only PCA (20)"] = (
            "Separate",
            Pipeline([
                ("preprocessor", build_ohe_only_pca_preprocessor(pre, n_components=20)),
                ("classifier", clone(clf)),
            ]),
        )

    if mode in ("joined", "all"):
        variants["Join: Orig + PCA (10)"] = (
            "Joined",
            Pipeline([
                ("preprocessor", clone(pre)),
                (
                    "dr",
                    FeatureUnion([
                        ("orig", "passthrough"),
                        ("pca", PCA(n_components=10, random_state=RANDOM_STATE)),
                    ]),
                ),
                ("classifier", clone(clf)),
            ]),
        )
        variants["Join: Orig + OOF-LDA (1)"] = (
            "Joined",
            Pipeline([
                ("preprocessor", clone(pre)),
                (
                    "dr",
                    FeatureUnion([
                        ("orig", "passthrough"),
                        ("oof_lda", OutOfFoldLDA(n_splits=5, random_state=RANDOM_STATE)),
                    ]),
                ),
                ("classifier", clone(clf)),
            ]),
        )
        variants["Join: Orig + PCA(10) + OOF-LDA(1)"] = (
            "Joined",
            Pipeline([
                ("preprocessor", clone(pre)),
                (
                    "dr",
                    FeatureUnion([
                        ("orig", "passthrough"),
                        ("pca", PCA(n_components=10, random_state=RANDOM_STATE)),
                        ("oof_lda", OutOfFoldLDA(n_splits=5, random_state=RANDOM_STATE)),
                    ]),
                ),
                ("classifier", clone(clf)),
            ]),
        )

    return variants


# ==================== EVALUATION ====================

def evaluate_cv(pipe, X_train, y_train, splits):
    res = cross_validate(
        pipe,
        X_train,
        y_train,
        cv=splits,
        scoring=SCORING,
        return_train_score=True,
        return_estimator=True,
        n_jobs=1,
        error_score="raise",
    )
    est0 = res["estimator"][0]
    X_s = est0.named_steps["preprocessor"].transform(X_train.iloc[:5])
    if "dr" in est0.named_steps:
        X_s = est0.named_steps["dr"].transform(X_s)

    tr_auc = float(res["train_roc_auc"].mean())
    va_auc = float(res["test_roc_auc"].mean())
    return {
        "Dims": int(X_s.shape[1]),
        "Train AUC": tr_auc,
        "Val ROC-AUC": va_auc,
        "AUC Gap (pp)": (tr_auc - va_auc) * 100.0,
        "Val PR-AUC": float(res["test_pr_auc"].mean()),
        "Val Acc": float(res["test_accuracy"].mean()),
        "Val F1": float(res["test_f1"].mean()),
        "Fit Time (s)": float(res["fit_time"].mean()),
    }


def verify_on_test(pipe, X_train, y_train, X_test, y_test):
    m = clone(pipe)
    m.fit(X_train, y_train)
    probs = m.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "Test ROC-AUC": float(roc_auc_score(y_test, probs)),
        "Test PR-AUC": float(average_precision_score(y_test, probs)),
        "Test Acc": float(accuracy_score(y_test, preds)),
        "Test Prec": float(precision_score(y_test, preds, zero_division=0)),
        "Test Rec": float(recall_score(y_test, preds, zero_division=0)),
        "Test F1": float(f1_score(y_test, preds, zero_division=0)),
    }


def plot_results(df):
    models = df["Model"].unique()
    methods = list(df["Method"].unique())
    x = np.arange(len(models))
    width = 0.80 / len(methods)

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, method in enumerate(methods):
        vals = [
            df.loc[(df["Model"] == m) & (df["Method"] == method), "Val ROC-AUC"].values[0]
            for m in models
        ]
        offset = (i - (len(methods) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width, label=method)
        ax.bar_label(bars, fmt="%.4f", fontsize=7, padding=2, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel("Validation ROC-AUC (3-Fold StratifiedGroupKFold)")
    ax.set_title("Separate vs. Joined PCA & Out-of-Fold LDA Across All Tuned Models")
    ax.set_ylim(0.75, 0.92)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "pca_lda_separate_vs_joined.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==================== MAIN ====================

def main():
    parser = argparse.ArgumentParser(description="Separate vs Joined PCA & LDA Experiments")
    parser.add_argument("--model", choices=["all", "hgb", "rf", "lr"], default="all")
    parser.add_argument("--mode", choices=["all", "separate", "joined"], default="all")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 85)
    print("IMPROVED PCA & LDA EXPERIMENTS (SEPARATE vs JOINED, LEAK-FREE OUT-OF-FOLD LDA)")
    print("=" * 85)

    df = MakeClassificationCSV(include_additional=True)
    group_features = [
        col for col in df.columns
        if col != "IsCanceled" and col not in ADDITIONAL_FEATURES
    ]
    X_train, X_test, y_train, y_test, groups_train, groups_test = split_data(
        df, group_features=group_features
    )
    splits = list(
        StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE).split(
            X_train, y_train, groups_train
        )
    )

    tuned_models = {
        "hgb": ("HGB Tuned", build_final_hgb()),
        "rf": ("RF Tuned", build_final_rf()),
        "lr": ("LR Tuned", build_final_lr()),
    }
    selected_keys = list(tuned_models.keys()) if args.model == "all" else [args.model]

    rows = []
    decisions = {}
    winning_pipes = {}

    for key in selected_keys:
        model_label, base_pipe = tuned_models[key]
        print(f"\n==================== {model_label} ====================")
        variants = build_variants(base_pipe, mode=args.mode)

        model_rows = []
        orig_auc = None

        for method_name, (style, pipe) in variants.items():
            m = evaluate_cv(pipe, X_train, y_train, splits)
            if orig_auc is None:
                orig_auc = m["Val ROC-AUC"]
            delta = m["Val ROC-AUC"] - orig_auc
            row = {
                "Model": model_label,
                "Style": style,
                "Method": method_name,
                "Delta AUC": delta,
                **m,
            }
            rows.append(row)
            model_rows.append((row, pipe))
            print(
                f"  {method_name:35s} | Dims={m['Dims']:3d} | Val AUC={m['Val ROC-AUC']:.4f} "
                f"({delta:+.4f}) | Gap={m['AUC Gap (pp)']:+.2f}pp | F1={m['Val F1']:.4f} | "
                f"Acc={m['Val Acc']:.4f} | {m['Fit Time (s)']:.1f}s"
            )

        # Best overall by CV ROC-AUC (with gap <= 2.0pp discipline)
        valid_low_gap = [x for x in model_rows if x[0]["AUC Gap (pp)"] <= MAX_ALLOWED_GAP_PP]
        best_low_gap_row, best_low_gap_pipe = max(
            valid_low_gap or model_rows, key=lambda x: x[0]["Val ROC-AUC"]
        )
        best_raw_row, _ = max(model_rows, key=lambda x: x[0]["Val ROC-AUC"])

        if best_low_gap_row["Method"] == "None (Original)" or best_low_gap_row["Delta AUC"] < 0.001:
            rec = "KEEP ORIGINAL (None)"
            chosen_pipe = model_rows[0][1]
            chosen_method = "None (Original)"
        else:
            rec = f"KEEP {best_low_gap_row['Method']} (low-gap winner)"
            chosen_pipe = best_low_gap_pipe
            chosen_method = best_low_gap_row["Method"]

        winning_pipes[model_label] = (chosen_method, chosen_pipe)
        decisions[model_label] = {
            "original_cv_auc": round(orig_auc, 4),
            "best_low_gap_method": best_low_gap_row["Method"],
            "best_low_gap_cv_auc": round(best_low_gap_row["Val ROC-AUC"], 4),
            "best_low_gap_pp": round(best_low_gap_row["AUC Gap (pp)"], 2),
            "highest_raw_method": best_raw_row["Method"],
            "highest_raw_cv_auc": round(best_raw_row["Val ROC-AUC"], 4),
            "highest_raw_gap_pp": round(best_raw_row["AUC Gap (pp)"], 2),
            "recommendation": rec,
        }

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUTPUT_DIR / "pca_lda_separate_vs_joined.csv", index=False)

    if len(selected_keys) == 3:
        plot_results(res_df)

    # Final untouched test-set verification ONLY for RF Tuned (where Joined actually beat Original on CV!)
    test_check_rows = []
    if "rf" in selected_keys:
        print("\n" + "=" * 85)
        print("UNTOUCHED TEST-SET VERIFICATION FOR RF TUNED (WHERE JOINED BEAT ORIGINAL ON CV)")
        print("=" * 85)
        for label, pipe in [
            ("RF Tuned - Original (None)", build_final_rf()),
            ("RF Tuned - Joined: Orig + OOF-LDA(1)", build_rf_joined_oof_lda()),
            ("RF Tuned - Joined: Orig + PCA(10) + OOF-LDA(1)", build_rf_joined_pca_and_oof_lda()),
        ]:
            tm = verify_on_test(pipe, X_train, y_train, X_test, y_test)
            test_check_rows.append({"Model": label, **tm})
            print(
                f"  {label:48s} | Test AUC={tm['Test ROC-AUC']:.4f} | "
                f"PR-AUC={tm['Test PR-AUC']:.4f} | Acc={tm['Test Acc']:.4f} | F1={tm['Test F1']:.4f}"
            )
        pd.DataFrame(test_check_rows).to_csv(OUTPUT_DIR / "rf_joined_test_verification.csv", index=False)

    (OUTPUT_DIR / "decisions_summary_v2.json").write_text(
        json.dumps(decisions, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 95)
    print("FINAL DECISIONS PER TUNED MODEL (CV ROC-AUC + <=2pp GAP RULE)")
    print("=" * 95)
    for m_name, info in decisions.items():
        print(
            f"  {m_name:10s} -> {info['recommendation']} | "
            f"Orig={info['original_cv_auc']:.4f} | "
            f"Best(<=2pp)={info['best_low_gap_method']} ({info['best_low_gap_cv_auc']:.4f}, gap={info['best_low_gap_pp']}pp) | "
            f"MaxRaw={info['highest_raw_method']} ({info['highest_raw_cv_auc']:.4f}, gap={info['highest_raw_gap_pp']}pp)"
        )

    print("\nSaved all results and plot to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
