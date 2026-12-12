import argparse
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from hotel_booking.classification.data_split import split_data
from hotel_booking.classification.hgb_tuned import build_final_hgb
from hotel_booking.classification.lr_tuned import (
    LR_BASELINE_PARAMS,
    build_final_lr,
    build_tuned_lr,
)
from hotel_booking.classification.models import (
    HGB_FEATURES,
    LR_FEATURES,
    NN_FEATURES,
    RF_FEATURES,
    SVM_FEATURES,
    build_hgb,
    build_rf,
    build_selected_preprocessor,
    build_svm,
)
from hotel_booking.classification.pca_lda_experiments import OutOfFoldLDA
from hotel_booking.classification.preprocessing import (
    ADDITIONAL_FEATURES,
    MakeClassificationCSV,
)
from hotel_booking.classification.rf_tuned import build_final_rf
from hotel_booking.classification.svm_tuned import build_final_svm

# optional torch import for NN
try:
    import torch
    from hotel_booking.classification.nn_final import build_final_nn
    from hotel_booking.classification.nn_tuned import (
        NN_BASELINE_PARAMS,
        build_tuned_nn,
    )

    TORCH_AVAILABLE = True
    NN_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    TORCH_AVAILABLE = False
    NN_DEVICE = "cpu"


# ==================== PATHS & SETTINGS ====================

OUTPUT_DIR = ROOT / "outputs/results/main_for_all"

N_SPLITS = 3
RANDOM_STATE = 42
MAX_GAP_PP = 2.0


# ==================== EXTRA MODEL BUILDERS ====================

def build_final_lgbm():
    preprocessor = build_selected_preprocessor(HGB_FEATURES)
    model = LGBMClassifier(
        n_estimators=350,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])


# ==================== PCA & LDA VARIANTS ====================

def add_dr_variants(model_name, base_pipeline):
    pre = base_pipeline.named_steps["preprocessor"]
    clf = base_pipeline.named_steps["classifier"]

    return [
        # separate replacement
        (
            f"{model_name} + PCA(95%)",
            Pipeline([
                ("preprocessor", clone(pre)),
                ("dr", PCA(n_components=0.95, random_state=RANDOM_STATE)),
                ("classifier", clone(clf)),
            ]),
        ),
        (
            f"{model_name} + LDA(1)",
            Pipeline([
                ("preprocessor", clone(pre)),
                ("dr", LinearDiscriminantAnalysis(n_components=1)),
                ("classifier", clone(clf)),
            ]),
        ),
        (
            f"{model_name} + PCA+LDA (sep)",
            Pipeline([
                ("preprocessor", clone(pre)),
                (
                    "dr",
                    FeatureUnion([
                        ("pca", PCA(n_components=0.95, random_state=RANDOM_STATE)),
                        ("lda", LinearDiscriminantAnalysis(n_components=1)),
                    ]),
                ),
                ("classifier", clone(clf)),
            ]),
        ),
        # joined augmentation
        (
            f"{model_name} + Orig+OOF-LDA",
            Pipeline([
                ("preprocessor", clone(pre)),
                (
                    "dr",
                    FeatureUnion([
                        ("orig", "passthrough"),
                        ("lda", OutOfFoldLDA(n_splits=5, random_state=RANDOM_STATE)),
                    ]),
                ),
                ("classifier", clone(clf)),
            ]),
        ),
        (
            f"{model_name} + Orig+PCA+OOF-LDA",
            Pipeline([
                ("preprocessor", clone(pre)),
                (
                    "dr",
                    FeatureUnion([
                        ("orig", "passthrough"),
                        ("pca", PCA(n_components=10, random_state=RANDOM_STATE)),
                        ("lda", OutOfFoldLDA(n_splits=5, random_state=RANDOM_STATE)),
                    ]),
                ),
                ("classifier", clone(clf)),
            ]),
        ),
    ]


# ==================== SCORES & METRICS ====================

def get_scores_and_preds(model, X):
    # supports predict_proba (HGB/RF/LR/NN/LGBM) and decision_function (SVM)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)[:, 1]
        preds = (scores >= 0.5).astype(int)
    else:
        scores = model.decision_function(X)
        preds = (scores >= 0.0).astype(int)
    return scores, preds


def get_metrics(y_true, scores, preds):
    return {
        "Acc": accuracy_score(y_true, preds),
        "Prec": precision_score(y_true, preds, zero_division=0),
        "Rec": recall_score(y_true, preds, zero_division=0),
        "F1": f1_score(y_true, preds, zero_division=0),
        "AUC": roc_auc_score(y_true, scores),
        "PR-AUC": average_precision_score(y_true, scores),
    }


def evaluate_model(stage, name, model, X_train, y_train, X_test, y_test, splits):
    start = time.perf_counter()

    # cv & oof scores
    oof_scores = np.zeros(len(X_train), dtype=float)
    oof_preds = np.zeros(len(X_train), dtype=int)
    train_aucs = []
    val_aucs = []

    for tr_idx, val_idx in splits:
        fold_model = clone(model)
        fold_model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])

        tr_s, _ = get_scores_and_preds(fold_model, X_train.iloc[tr_idx])
        va_s, va_p = get_scores_and_preds(fold_model, X_train.iloc[val_idx])

        train_aucs.append(roc_auc_score(y_train.iloc[tr_idx], tr_s))
        val_aucs.append(roc_auc_score(y_train.iloc[val_idx], va_s))
        oof_scores[val_idx] = va_s
        oof_preds[val_idx] = va_p

    # full fit & test evaluation
    final_model = clone(model)
    final_model.fit(X_train, y_train)
    test_scores, test_preds = get_scores_and_preds(final_model, X_test)

    elapsed = time.perf_counter() - start
    cv_m = get_metrics(y_train, oof_scores, oof_preds)
    test_m = get_metrics(y_test, test_scores, test_preds)

    train_auc = float(np.mean(train_aucs))
    cv_auc = float(np.mean(val_aucs))
    gap_pp = (train_auc - cv_auc) * 100.0

    row = {
        "Stage": stage,
        "Model": name,
        "Train AUC": train_auc,
        "CV AUC": cv_auc,
        "Gap (pp)": gap_pp,
        "CV Acc": cv_m["Acc"],
        "Test Acc": test_m["Acc"],
        "Test Prec": test_m["Prec"],
        "Test Rec": test_m["Rec"],
        "Test F1": test_m["F1"],
        "Test AUC": test_m["AUC"],
        "Test PR-AUC": test_m["PR-AUC"],
        "Time (s)": elapsed,
    }

    print(
        f"  {name:34s} | CV AUC={cv_auc:.4f} (Gap={gap_pp:+.2f}pp) | "
        f"Test Acc={test_m['Acc']:.4f} | Test F1={test_m['F1']:.4f} | "
        f"Test AUC={test_m['AUC']:.4f} | {elapsed:.1f}s"
    )
    return row, oof_scores, test_scores


# ==================== STACKING EVALUATION ====================

def evaluate_stacking(name, base_names, oof_store, test_store, y_train, y_test, splits, class_weight="balanced"):
    start = time.perf_counter()

    oof_df = pd.DataFrame({k: oof_store[k] for k in base_names})
    test_df = pd.DataFrame({k: test_store[k] for k in base_names})

    # scale mixed probs & SVM decision scores before meta-model
    meta = Pipeline([
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                C=1.0,
                class_weight=class_weight,
                max_iter=1000,
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    # meta cv
    meta_oof = np.zeros(len(oof_df), dtype=float)
    train_aucs = []
    val_aucs = []

    for tr_idx, val_idx in splits:
        m = clone(meta)
        m.fit(oof_df.iloc[tr_idx], y_train.iloc[tr_idx])
        tr_p = m.predict_proba(oof_df.iloc[tr_idx])[:, 1]
        va_p = m.predict_proba(oof_df.iloc[val_idx])[:, 1]
        train_aucs.append(roc_auc_score(y_train.iloc[tr_idx], tr_p))
        val_aucs.append(roc_auc_score(y_train.iloc[val_idx], va_p))
        meta_oof[val_idx] = va_p

    # meta full fit & test
    meta.fit(oof_df, y_train)
    test_probs = meta.predict_proba(test_df)[:, 1]
    coefs = meta.named_steps["clf"].coef_[0]
    weights = {k: round(float(w), 3) for k, w in zip(base_names, coefs)}

    elapsed = time.perf_counter() - start
    cv_m = get_metrics(y_train, meta_oof, (meta_oof >= 0.5).astype(int))
    test_m = get_metrics(y_test, test_probs, (test_probs >= 0.5).astype(int))

    train_auc = float(np.mean(train_aucs))
    cv_auc = float(np.mean(val_aucs))
    gap_pp = (train_auc - cv_auc) * 100.0

    row = {
        "Stage": "4. Stacking",
        "Model": name,
        "Train AUC": train_auc,
        "CV AUC": cv_auc,
        "Gap (pp)": gap_pp,
        "CV Acc": cv_m["Acc"],
        "Test Acc": test_m["Acc"],
        "Test Prec": test_m["Prec"],
        "Test Rec": test_m["Rec"],
        "Test F1": test_m["F1"],
        "Test AUC": test_m["AUC"],
        "Test PR-AUC": test_m["PR-AUC"],
        "Time (s)": elapsed,
    }

    print(
        f"  {name:34s} | CV AUC={cv_auc:.4f} (Gap={gap_pp:+.2f}pp) | "
        f"Test Acc={test_m['Acc']:.4f} | Test F1={test_m['F1']:.4f} | "
        f"Test AUC={test_m['AUC']:.4f} | Weights={weights}"
    )
    return row


# ==================== MAIN PIPELINE ====================

def main():
    parser = argparse.ArgumentParser(description="All Classification Models Pipeline")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        choices=["all", "hgb", "rf", "lr", "svm", "nn", "lgbm"],
        help="Models to run (default: all)",
    )
    args = parser.parse_args()

    selected = {"hgb", "rf", "lr", "svm", "nn", "lgbm"} if "all" in args.models else set(args.models)

    print("=" * 95)
    print("HOTEL CANCELLATION CLASSIFICATION - ALL MODELS (HGB, RF, LR, SVM, NN, LGBM)")
    print("=" * 95)

    if "nn" in selected and not TORCH_AVAILABLE:
        print("\n[Note] PyTorch (torch) is not installed in this Python environment -> skipping NN.")
        print("       Run in your PyTorch/CUDA environment (or install torch) to include NN.")
        selected.discard("nn")
    elif "nn" in selected:
        print(f"\nPyTorch NN enabled on device: {NN_DEVICE}")

    # load data
    df = MakeClassificationCSV(include_additional=True)

    # split data (original groups)
    group_features = [
        col for col in df.columns
        if col != "IsCanceled" and col not in ADDITIONAL_FEATURES
    ]
    X_train, X_test, y_train, y_test, groups_train, groups_test = split_data(
        df, group_features=group_features
    )

    # cv folds
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(cv.split(X_train, y_train, groups_train))

    all_rows = []
    oof_store = {}
    test_store = {}

    # ==================== 1. BASELINE MODELS ====================
    print("\n" + "=" * 95)
    print("STAGE 1: BASELINE MODELS (BALANCED)")
    print("=" * 95)

    baseline_models = []
    if "hgb" in selected:
        baseline_models.append(("HGB Baseline", build_hgb(HGB_FEATURES, class_weight="balanced")))
    if "rf" in selected:
        baseline_models.append(("RF Baseline", build_rf(RF_FEATURES, class_weight="balanced")))
    if "lr" in selected:
        baseline_models.append(("LR Baseline", build_tuned_lr(LR_FEATURES, params=LR_BASELINE_PARAMS.copy())))
    if "svm" in selected:
        baseline_models.append((
            "SVM Baseline",
            build_svm(selected_features=SVM_FEATURES, C=1.0, gamma="scale", class_weight="balanced"),
        ))
    if "nn" in selected and TORCH_AVAILABLE:
        baseline_models.append((
            "NN Baseline",
            build_tuned_nn(
                selected_features=NN_FEATURES,
                params=NN_BASELINE_PARAMS.copy(),
                device=NN_DEVICE,
                verbose=False,
            ),
        ))

    for name, model in baseline_models:
        row, oof_s, test_s = evaluate_model(
            "1. Baseline", name, model, X_train, y_train, X_test, y_test, splits
        )
        all_rows.append(row)
        oof_store[name] = oof_s
        test_store[name] = test_s

    # ==================== 2. TUNED MODELS (LATEST) ====================
    print("\n" + "=" * 95)
    print("STAGE 2: TUNED MODELS (LATEST FINAL PARAMS)")
    print("=" * 95)

    tuned_for_dr = []
    tuned_models = []
    if "hgb" in selected:
        m = ("HGB Tuned", build_final_hgb())
        tuned_models.append(m)
        tuned_for_dr.append(m)
    if "rf" in selected:
        m = ("RF Tuned", build_final_rf())
        tuned_models.append(m)
        tuned_for_dr.append(m)
    if "lr" in selected:
        m = ("LR Tuned", build_final_lr())
        tuned_models.append(m)
        tuned_for_dr.append(m)
    if "svm" in selected:
        m = ("SVM Tuned", build_final_svm())
        tuned_models.append(m)
        tuned_for_dr.append(m)
    if "nn" in selected and TORCH_AVAILABLE:
        m = ("NN Tuned", build_final_nn(device=NN_DEVICE, verbose=False))
        tuned_models.append(m)
        tuned_for_dr.append(m)
    if "lgbm" in selected:
        tuned_models.append(("LightGBM Tuned", build_final_lgbm()))

    for name, model in tuned_models:
        row, oof_s, test_s = evaluate_model(
            "2. Tuned", name, model, X_train, y_train, X_test, y_test, splits
        )
        all_rows.append(row)
        oof_store[name] = oof_s
        test_store[name] = test_s

    # ==================== 3. PCA & LDA COMBINATIONS ====================
    print("\n" + "=" * 95)
    print("STAGE 3: PCA & LDA COMBINATIONS (ON ALL TUNED MODELS)")
    print("=" * 95)

    for base_name, base_pipe in tuned_for_dr:
        print(f"\n--- {base_name} ---")
        for dr_name, dr_pipe in add_dr_variants(base_name, base_pipe):
            row, oof_s, test_s = evaluate_model(
                "3. PCA/LDA", dr_name, dr_pipe, X_train, y_train, X_test, y_test, splits
            )
            all_rows.append(row)
            oof_store[dr_name] = oof_s
            test_store[dr_name] = test_s

    # ==================== 4. STACKING MODELS ====================
    base_avail = [n for n, _ in baseline_models]
    tuned_core = [
        n for n in ["HGB Tuned", "RF Tuned + Orig+OOF-LDA", "SVM Tuned", "NN Tuned"]
        if n in oof_store
    ]
    tuned_plus_lgbm = [
        n for n in ["HGB Tuned", "RF Tuned + Orig+OOF-LDA", "SVM Tuned", "NN Tuned", "LightGBM Tuned"]
        if n in oof_store
    ]

    stacking_configs = []
    if len(base_avail) >= 2:
        stacking_configs.append(("Stacking: All Baseline (bal)", base_avail, "balanced"))
    if len(tuned_core) >= 2:
        stacking_configs.append(("Stacking: Tuned Core (bal)", tuned_core, "balanced"))
    if len(tuned_plus_lgbm) >= 2 and "LightGBM Tuned" in oof_store:
        stacking_configs.append(("Stacking: Tuned+LGBM (bal)", tuned_plus_lgbm, "balanced"))
        stacking_configs.append(("Stacking: Tuned+LGBM (unw)", tuned_plus_lgbm, None))

    if stacking_configs:
        print("\n" + "=" * 95)
        print("STAGE 4: STACKING MODELS (LEAK-FREE OOF)")
        print("=" * 95)
        for s_name, members, cw in stacking_configs:
            row = evaluate_stacking(
                s_name, members, oof_store, test_store, y_train, y_test, splits, class_weight=cw
            )
            all_rows.append(row)

    # ==================== 5. FINAL COMPARISON & WINNER ====================
    results_df = pd.DataFrame(all_rows).sort_values("CV AUC", ascending=False).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "_".join(sorted(selected)) if "all" not in args.models else "all_models"
    csv_path = OUTPUT_DIR / f"{tag}_comparison.csv"
    results_df.to_csv(csv_path, index=False)

    print("\n" + "=" * 128)
    print("FINAL COMPARISON TABLE (RANKED BY CV ROC-AUC)")
    print("=" * 128)
    print(results_df.round(4).to_string(index=False))

    # best model by CV ROC-AUC with gap <= 2pp
    low_gap_df = results_df[results_df["Gap (pp)"] <= MAX_GAP_PP]
    best = low_gap_df.iloc[0] if not low_gap_df.empty else results_df.iloc[0]

    print("\n" + "=" * 95)
    print(f"BEST MODEL (CV ROC-AUC, GAP <= {MAX_GAP_PP:.1f}pp): {best['Model']}")
    print("=" * 95)
    print(f"  Stage:       {best['Stage']}")
    print(f"  CV ROC-AUC:  {best['CV AUC']:.4f}  (Gap: {best['Gap (pp)']:+.2f}pp)")
    print(f"  Test AUC:    {best['Test AUC']:.4f}  |  Test PR-AUC: {best['Test PR-AUC']:.4f}")
    print(f"  Test Acc:    {best['Test Acc']:.4f}  |  Test F1:     {best['Test F1']:.4f}")
    print(f"  Test Prec:   {best['Test Prec']:.4f}  |  Test Rec:    {best['Test Rec']:.4f}")
    print(f"\nSaved master table to: {csv_path}")

    return results_df


if __name__ == "__main__":
    main()
