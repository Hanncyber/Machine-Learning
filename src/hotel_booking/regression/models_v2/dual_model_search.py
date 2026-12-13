"""Constrained Optuna Dual Search (Model Selection + Hyperparameter Tuning, CV-Only).

Implements Combined Algorithm Selection & Hyperparameter Optimization (CASH) strictly on
``regression_v2_train.csv`` (0% held-out test access):

1. Maintains a registry dictionary ``MODEL_REGISTRY`` of **uninstantiated** model classes
   (``XGBRegressor``, ``LGBMRegressor``, ``CatBoostRegressor``,
   ``HistGradientBoostingRegressor``, ``RandomForestRegressor``) along with each model's
   preprocessing family and conditional Optuna hyperparameter search space.
2. In every Optuna trial, Optuna first picks a model key from ``MODEL_REGISTRY``, then
   samples ONLY that model's hyperparameters and instantiates ``model_cls(**params)``
   fresh inside each CV fold.
3. Enforces a scale-aware healthy generalization-gap constraint via Optuna's native
   constrained TPE sampler (``trial.set_constraint``):
       ``|Val RMSE - Train RMSE| / Val RMSE <= max_rel_gap`` (default ``0.15`` = ``15%``,
       dead-center of the textbook ``5%-25%`` balanced model band).
4. Selects the **top 3 distinct feasible models** (lowest CV Val RMSE among trials with
   relative gap ``<= 15%``) and verifies each model + their equal-weight 3-model ensemble
   on full 5-fold training CV.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hotel_booking.regression.dataset_v2 import V2_TRAIN_PATH  # noqa: E402
from hotel_booking.regression.models_v2.cv_utils import (  # noqa: E402
    DEFAULT_CV_FOLDS,
    DEFAULT_RANDOM_STATE,
    V2_MODEL_RESULTS_DIR,
    load_v2_train_xy,
    save_cv_summary,
)
from hotel_booking.regression.preprocessing_v2 import (  # noqa: E402
    V2_CATEGORICAL_FEATURES,
    build_v2_catboost_preprocessor,
    build_v2_native_categorical_preprocessor,
    build_v2_ohe_preprocessor,
)

DEFAULT_OUTPUT_PATH = V2_MODEL_RESULTS_DIR / "dual_search_rel15_cv.json"
DEFAULT_MAX_REL_GAP = 0.15  # Train RMSE at most 15% lower than Val RMSE (healthy 5-25% band)
DEFAULT_SEARCH_FOLDS = 5


@dataclass(frozen=True)
class ModelSpec:
    """Registry entry holding an uninstantiated estimator class and its search space."""

    name: str
    estimator_cls: type[Any]
    preprocessor_kind: str  # "native_cat", "catboost", or "ohe"
    fixed_params: dict[str, Any]
    suggest_params: Callable[[optuna.Trial], dict[str, Any]]
    seed_trial: dict[str, Any]


def _suggest_xgboost(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("xgboost__n_estimators", 350, 1400, step=50),
        "learning_rate": trial.suggest_float("xgboost__learning_rate", 0.02, 0.09, log=True),
        "max_depth": trial.suggest_int("xgboost__max_depth", 4, 7),
        "min_child_weight": trial.suggest_float("xgboost__min_child_weight", 8.0, 120.0, log=True),
        "subsample": trial.suggest_float("xgboost__subsample", 0.60, 0.90),
        "colsample_bytree": trial.suggest_float("xgboost__colsample_bytree", 0.45, 0.85),
        "reg_lambda": trial.suggest_float("xgboost__reg_lambda", 3.0, 100.0, log=True),
        "reg_alpha": trial.suggest_float("xgboost__reg_alpha", 0.1, 20.0, log=True),
        "gamma": trial.suggest_float("xgboost__gamma", 0.0, 5.0),
        "max_cat_to_onehot": trial.suggest_int("xgboost__max_cat_to_onehot", 4, 16),
        "max_cat_threshold": trial.suggest_int("xgboost__max_cat_threshold", 16, 64),
    }


def _suggest_lightgbm(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("lightgbm__n_estimators", 400, 1500, step=100),
        "learning_rate": trial.suggest_float("lightgbm__learning_rate", 0.02, 0.09, log=True),
        "num_leaves": trial.suggest_int("lightgbm__num_leaves", 20, 80),
        "max_depth": trial.suggest_int("lightgbm__max_depth", 5, 12),
        "min_child_samples": trial.suggest_int("lightgbm__min_child_samples", 20, 120),
        "subsample": trial.suggest_float("lightgbm__subsample", 0.60, 0.92),
        "colsample_bytree": trial.suggest_float("lightgbm__colsample_bytree", 0.50, 0.90),
        "reg_lambda": trial.suggest_float("lightgbm__reg_lambda", 2.0, 80.0, log=True),
        "reg_alpha": trial.suggest_float("lightgbm__reg_alpha", 0.05, 15.0, log=True),
        "path_smooth": trial.suggest_float("lightgbm__path_smooth", 0.5, 50.0, log=True),
        "cat_smooth": trial.suggest_float("lightgbm__cat_smooth", 5.0, 80.0, log=True),
        "min_data_per_group": trial.suggest_int("lightgbm__min_data_per_group", 20, 120),
        "extra_trees": trial.suggest_categorical("lightgbm__extra_trees", [False, True]),
    }


def _suggest_catboost(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "iterations": trial.suggest_int("catboost__iterations", 1000, 2000, step=200),
        "learning_rate": trial.suggest_float("catboost__learning_rate", 0.04, 0.11, log=True),
        "depth": trial.suggest_int("catboost__depth", 6, 8),
        "l2_leaf_reg": trial.suggest_float("catboost__l2_leaf_reg", 3.0, 45.0, log=True),
        "random_strength": trial.suggest_float("catboost__random_strength", 1.0, 6.0, log=True),
        "rsm": trial.suggest_float("catboost__rsm", 0.60, 0.95),
        "bagging_temperature": trial.suggest_float("catboost__bagging_temperature", 0.1, 1.2),
    }


def _suggest_hgbr(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "max_iter": trial.suggest_int("hgbr__max_iter", 250, 1200, step=50),
        "learning_rate": trial.suggest_float("hgbr__learning_rate", 0.02, 0.09, log=True),
        "max_leaf_nodes": trial.suggest_int("hgbr__max_leaf_nodes", 20, 75),
        "max_depth": trial.suggest_int("hgbr__max_depth", 6, 14),
        "min_samples_leaf": trial.suggest_int("hgbr__min_samples_leaf", 20, 120),
        "l2_regularization": trial.suggest_float("hgbr__l2_regularization", 0.5, 60.0, log=True),
        "max_features": trial.suggest_float("hgbr__max_features", 0.45, 0.90),
    }


def _suggest_random_forest(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("random_forest__n_estimators", 80, 160, step=20),
        "max_depth": trial.suggest_int("random_forest__max_depth", 10, 18),
        "min_samples_leaf": trial.suggest_int("random_forest__min_samples_leaf", 10, 50),
        "max_features": trial.suggest_float("random_forest__max_features", 0.40, 0.85),
    }


# Registry of UNINSTANTIATED model classes + their conditional <= 15% relative-gap spaces.
MODEL_REGISTRY: dict[str, ModelSpec] = {
    "xgboost": ModelSpec(
        name="XGBRegressor (Native Cat)",
        estimator_cls=XGBRegressor,
        preprocessor_kind="native_cat",
        fixed_params={
            "enable_categorical": True,
            "tree_method": "hist",
            "random_state": DEFAULT_RANDOM_STATE,
            "n_jobs": -1,
        },
        suggest_params=_suggest_xgboost,
        seed_trial={
            "model": "xgboost",
            "xgboost__n_estimators": 1000,
            "xgboost__learning_rate": 0.03,
            "xgboost__max_depth": 6,
            "xgboost__min_child_weight": 35.0,
            "xgboost__subsample": 0.75,
            "xgboost__colsample_bytree": 0.55,
            "xgboost__reg_lambda": 30.0,
            "xgboost__reg_alpha": 3.0,
            "xgboost__gamma": 1.0,
            "xgboost__max_cat_to_onehot": 12,
            "xgboost__max_cat_threshold": 32,
        },
    ),
    "lightgbm": ModelSpec(
        name="LGBMRegressor",
        estimator_cls=LGBMRegressor,
        preprocessor_kind="native_cat",
        fixed_params={
            "subsample_freq": 1,
            "random_state": DEFAULT_RANDOM_STATE,
            "n_jobs": -1,
            "verbosity": -1,
        },
        suggest_params=_suggest_lightgbm,
        seed_trial={
            "model": "lightgbm",
            "lightgbm__n_estimators": 700,
            "lightgbm__learning_rate": 0.0326,
            "lightgbm__num_leaves": 64,
            "lightgbm__max_depth": 10,
            "lightgbm__min_child_samples": 109,
            "lightgbm__subsample": 0.75,
            "lightgbm__colsample_bytree": 0.55,
            "lightgbm__reg_lambda": 27.8,
            "lightgbm__reg_alpha": 3.8,
            "lightgbm__path_smooth": 6.6,
            "lightgbm__cat_smooth": 42.4,
            "lightgbm__min_data_per_group": 69,
            "lightgbm__extra_trees": False,
        },
    ),
    "catboost": ModelSpec(
        name="CatBoostRegressor",
        estimator_cls=CatBoostRegressor,
        preprocessor_kind="catboost",
        fixed_params={
            "loss_function": "RMSE",
            "eval_metric": "RMSE",
            "border_count": 128,
            "random_seed": DEFAULT_RANDOM_STATE,
            "thread_count": -1,
            "verbose": 0,
            "allow_writing_files": False,
        },
        suggest_params=_suggest_catboost,
        seed_trial={
            "model": "catboost",
            "catboost__iterations": 1600,
            "catboost__learning_rate": 0.065,
            "catboost__depth": 7,
            "catboost__l2_leaf_reg": 12.0,
            "catboost__random_strength": 2.5,
            "catboost__rsm": 0.80,
            "catboost__bagging_temperature": 0.5,
        },
    ),
    "hgbr": ModelSpec(
        name="HistGradientBoostingRegressor",
        estimator_cls=HistGradientBoostingRegressor,
        preprocessor_kind="native_cat",
        fixed_params={
            "categorical_features": "from_dtype",
            "random_state": DEFAULT_RANDOM_STATE,
        },
        suggest_params=_suggest_hgbr,
        seed_trial={
            "model": "hgbr",
            "hgbr__max_iter": 1100,
            "hgbr__learning_rate": 0.0494,
            "hgbr__max_leaf_nodes": 59,
            "hgbr__max_depth": 6,
            "hgbr__min_samples_leaf": 117,
            "hgbr__l2_regularization": 26.9,
            "hgbr__max_features": 0.55,
        },
    ),
    "random_forest": ModelSpec(
        name="RandomForestRegressor",
        estimator_cls=RandomForestRegressor,
        preprocessor_kind="ohe",
        fixed_params={
            "random_state": DEFAULT_RANDOM_STATE,
            "n_jobs": -1,
        },
        suggest_params=_suggest_random_forest,
        seed_trial={
            "model": "random_forest",
            "random_forest__n_estimators": 140,
            "random_forest__max_depth": 16,
            "random_forest__min_samples_leaf": 10,
            "random_forest__max_features": 0.84,
        },
    ),
}


def build_pipeline_from_registry(model_key: str, tuned_params: dict[str, Any]) -> Pipeline:
    """Instantiate a fresh (preprocessor + estimator) Pipeline from ``MODEL_REGISTRY``."""
    spec = MODEL_REGISTRY[model_key]
    merged_params = {**spec.fixed_params, **tuned_params}
    if spec.preprocessor_kind == "native_cat":
        prep = build_v2_native_categorical_preprocessor()
        est = spec.estimator_cls(**merged_params)
    elif spec.preprocessor_kind == "catboost":
        prep = build_v2_catboost_preprocessor()
        est = spec.estimator_cls(**merged_params, cat_features=list(V2_CATEGORICAL_FEATURES))
    elif spec.preprocessor_kind == "ohe":
        prep = build_v2_ohe_preprocessor(min_frequency=10)
        est = spec.estimator_cls(**merged_params)
    else:
        raise ValueError(f"Unknown preprocessor_kind: {spec.preprocessor_kind!r}")
    return Pipeline([("preprocessor", prep), ("model", est)])


def _precompute_all_fold_views(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_splits: int,
    random_state: int,
    active_keys: list[str],
) -> dict[str, list[tuple[Any, np.ndarray, Any, np.ndarray]]]:
    """Fit each needed preprocessor family strictly inside each CV training fold once."""
    needed_kinds = {MODEL_REGISTRY[k].preprocessor_kind for k in active_keys}
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y_arr = y.to_numpy(dtype=float)
    cat_cols = list(V2_CATEGORICAL_FEATURES)

    views: dict[str, list[tuple[Any, np.ndarray, Any, np.ndarray]]] = {
        kind: [] for kind in needed_kinds
    }
    for tr_idx, val_idx in kf.split(X):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y_arr[tr_idx], y_arr[val_idx]

        if "native_cat" in needed_kinds:
            prep = build_v2_native_categorical_preprocessor().fit(X_tr)
            views["native_cat"].append((prep.transform(X_tr), y_tr, prep.transform(X_val), y_val))
        if "catboost" in needed_kinds:
            prep = build_v2_catboost_preprocessor().fit(X_tr)
            tr_pool = Pool(prep.transform(X_tr), y_tr, cat_features=cat_cols)
            val_pool = Pool(prep.transform(X_val), cat_features=cat_cols)
            views["catboost"].append((tr_pool, y_tr, val_pool, y_val))
        if "ohe" in needed_kinds:
            prep = build_v2_ohe_preprocessor(min_frequency=10).fit(X_tr)
            views["ohe"].append((prep.transform(X_tr), y_tr, prep.transform(X_val), y_val))
    return views


def select_top_distinct_feasible_models(
    trials: list[optuna.trial.FrozenTrial],
    *,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Return the best feasible trial for each distinct model family, ordered by Val RMSE."""
    best_per_model: dict[str, dict[str, Any]] = {}
    for t in trials:
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        if not t.user_attrs.get("feasible", False):
            continue
        model_key = str(t.user_attrs["model_key"])
        val_rmse = float(t.user_attrs["val_rmse"])
        prev = best_per_model.get(model_key)
        if prev is None or val_rmse < prev["search_val_rmse"]:
            best_per_model[model_key] = {
                "model_key": model_key,
                "model_name": MODEL_REGISTRY[model_key].name,
                "trial_number": t.number,
                "search_train_rmse": round(float(t.user_attrs["train_rmse"]), 4),
                "search_val_rmse": round(val_rmse, 4),
                "search_gap": round(float(t.user_attrs["gap"]), 4),
                "search_rel_gap_pct": round(float(t.user_attrs["rel_gap_pct"]), 2),
                "params": dict(t.user_attrs["estimator_params"]),
            }
    ranked = sorted(best_per_model.values(), key=lambda item: item["search_val_rmse"])
    return ranked[:top_k]


def _verify_top_models_and_ensemble_5fold(
    top_models: list[dict[str, Any]],
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_splits: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
    max_rel_gap: float = DEFAULT_MAX_REL_GAP,
) -> dict[str, Any]:
    """Evaluate top feasible models + their equal-weight ensemble on full 5-fold CV."""
    if not top_models:
        return {"individual_models": {}, "equal_ensemble": None}

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(kf.split(X))
    y_arr = y.to_numpy(dtype=float)

    tr_rmses: dict[str, list[float]] = {m["model_key"]: [] for m in top_models}
    val_rmses: dict[str, list[float]] = {m["model_key"]: [] for m in top_models}
    val_maes: dict[str, list[float]] = {m["model_key"]: [] for m in top_models}
    val_r2s: dict[str, list[float]] = {m["model_key"]: [] for m in top_models}

    ens_tr_rmses: list[float] = []
    ens_val_rmses: list[float] = []
    ens_val_maes: list[float] = []
    ens_val_r2s: list[float] = []

    for fold_num, (tr_idx, val_idx) in enumerate(splits, start=1):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_val = X.iloc[val_idx]
        y_tr_arr, y_val_arr = y_arr[tr_idx], y_arr[val_idx]

        fold_tr_preds: list[np.ndarray] = []
        fold_val_preds: list[np.ndarray] = []
        for entry in top_models:
            key = entry["model_key"]
            pipe = build_pipeline_from_registry(key, entry["params"]).fit(X_tr, y_tr)
            p_tr = np.asarray(pipe.predict(X_tr), dtype=float)
            p_val = np.asarray(pipe.predict(X_val), dtype=float)
            fold_tr_preds.append(p_tr)
            fold_val_preds.append(p_val)

            tr_rmses[key].append(float(root_mean_squared_error(y_tr_arr, p_tr)))
            val_rmses[key].append(float(root_mean_squared_error(y_val_arr, p_val)))
            val_maes[key].append(float(mean_absolute_error(y_val_arr, p_val)))
            val_r2s[key].append(float(r2_score(y_val_arr, p_val)))

        ens_tr = np.mean(np.column_stack(fold_tr_preds), axis=1)
        ens_val = np.mean(np.column_stack(fold_val_preds), axis=1)
        ens_tr_rmses.append(float(root_mean_squared_error(y_tr_arr, ens_tr)))
        ens_val_rmses.append(float(root_mean_squared_error(y_val_arr, ens_val)))
        ens_val_maes.append(float(mean_absolute_error(y_val_arr, ens_val)))
        ens_val_r2s.append(float(r2_score(y_val_arr, ens_val)))
        ens_fold_rel = (ens_val_rmses[-1] - ens_tr_rmses[-1]) / max(ens_val_rmses[-1], 1e-9)
        print(
            f"  5-Fold Verify {fold_num}/{n_splits} | "
            + " | ".join(
                f"{m['model_key']}={val_rmses[m['model_key']][-1]:.4f}" for m in top_models
            )
            + f" | Ensemble={ens_val_rmses[-1]:.4f} (rel_gap={ens_fold_rel * 100:+.1f}%)",
            flush=True,
        )

    indiv_summary: dict[str, Any] = {}
    for entry in top_models:
        k = entry["model_key"]
        tr_mean = float(np.mean(tr_rmses[k]))
        va_mean = float(np.mean(val_rmses[k]))
        gap = va_mean - tr_mean
        rel_gap = gap / max(va_mean, 1e-9)
        indiv_summary[k] = {
            "model_name": entry["model_name"],
            "params": entry["params"],
            "train_rmse_mean": round(tr_mean, 4),
            "val_rmse_mean": round(va_mean, 4),
            "val_rmse_std": round(float(np.std(val_rmses[k], ddof=1)) if n_splits > 1 else 0.0, 4),
            "gap_val_minus_train": round(gap, 4),
            "rel_gap_pct": round(rel_gap * 100.0, 2),
            "meets_gap_constraint": bool(abs(rel_gap) <= max_rel_gap),
            "val_mae_mean": round(float(np.mean(val_maes[k])), 4),
            "val_r2_mean": round(float(np.mean(val_r2s[k])), 4),
            "fold_val_rmse": [round(v, 4) for v in val_rmses[k]],
        }

    ens_tr_mean = float(np.mean(ens_tr_rmses))
    ens_val_mean = float(np.mean(ens_val_rmses))
    ens_gap = ens_val_mean - ens_tr_mean
    ens_rel_gap = ens_gap / max(ens_val_mean, 1e-9)
    ensemble_summary = {
        "member_models": [m["model_key"] for m in top_models],
        "weights": "equal",
        "train_rmse_mean": round(ens_tr_mean, 4),
        "val_rmse_mean": round(ens_val_mean, 4),
        "val_rmse_std": round(float(np.std(ens_val_rmses, ddof=1)) if n_splits > 1 else 0.0, 4),
        "gap_val_minus_train": round(ens_gap, 4),
        "rel_gap_pct": round(ens_rel_gap * 100.0, 2),
        "meets_gap_constraint": bool(abs(ens_rel_gap) <= max_rel_gap),
        "val_mae_mean": round(float(np.mean(ens_val_maes)), 4),
        "val_r2_mean": round(float(np.mean(ens_val_r2s)), 4),
        "fold_val_rmse": [round(v, 4) for v in ens_val_rmses],
    }
    return {"individual_models": indiv_summary, "equal_ensemble": ensemble_summary}


def run_dual_model_search_cv(
    train_path: Path = V2_TRAIN_PATH,
    *,
    model_keys: list[str] | None = None,
    n_trials: int = 60,
    search_splits: int = DEFAULT_SEARCH_FOLDS,
    verify_splits: int = DEFAULT_CV_FOLDS,
    max_rel_gap: float = DEFAULT_MAX_REL_GAP,
    top_k: int = 3,
    random_state: int = DEFAULT_RANDOM_STATE,
    output_path: Path | None = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Run constrained dual search (model + hyperparameters, |Val - Train| / Val <= max_rel_gap)."""
    t0 = time.perf_counter()
    active_keys = list(MODEL_REGISTRY.keys() if model_keys is None else model_keys)
    unknown = [k for k in active_keys if k not in MODEL_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown model keys in model_keys: {unknown}")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X, y = load_v2_train_xy(train_path)
    fold_views = _precompute_all_fold_views(
        X, y, n_splits=search_splits, random_state=random_state, active_keys=active_keys
    )

    def objective(trial: optuna.Trial) -> float:
        model_key = trial.suggest_categorical("model", active_keys)
        spec = MODEL_REGISTRY[model_key]
        sampled = spec.suggest_params(trial)
        merged = {**spec.fixed_params, **sampled}

        tr_scores: list[float] = []
        val_scores: list[float] = []
        for X_tr_f, y_tr_f, X_val_f, y_val_f in fold_views[spec.preprocessor_kind]:
            est = spec.estimator_cls(**merged)
            if spec.preprocessor_kind == "catboost":
                est.fit(X_tr_f)
                p_tr = np.asarray(est.predict(X_tr_f), dtype=float)
                p_val = np.asarray(est.predict(X_val_f), dtype=float)
            else:
                est.fit(X_tr_f, y_tr_f)
                p_tr = np.asarray(est.predict(X_tr_f), dtype=float)
                p_val = np.asarray(est.predict(X_val_f), dtype=float)
            tr_scores.append(float(root_mean_squared_error(y_tr_f, p_tr)))
            val_scores.append(float(root_mean_squared_error(y_val_f, p_val)))

        tr_mean = float(np.mean(tr_scores))
        val_mean = float(np.mean(val_scores))
        gap = val_mean - tr_mean
        rel_gap = gap / max(val_mean, 1e-9)
        violation = abs(rel_gap) - float(max_rel_gap)
        feasible = bool(violation <= 0.0)

        trial.set_user_attr("model_key", model_key)
        trial.set_user_attr("estimator_params", sampled)
        trial.set_user_attr("train_rmse", tr_mean)
        trial.set_user_attr("val_rmse", val_mean)
        trial.set_user_attr("gap", gap)
        trial.set_user_attr("rel_gap_pct", rel_gap * 100.0)
        trial.set_user_attr("gap_violation", violation)
        trial.set_user_attr("feasible", feasible)
        trial.set_constraint(0, violation)
        return val_mean

    study = optuna.create_study(
        study_name="v2_dual_model_search_rel15_constrained",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )

    # Enqueue 1 well-regularized seed trial per model so every family starts explored.
    for key in active_keys[:n_trials]:
        study.enqueue_trial(dict(MODEL_REGISTRY[key].seed_trial))

    def _log_trial(study_obj: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        del study_obj
        if trial.state == optuna.trial.TrialState.COMPLETE:
            tag = "OK  " if trial.user_attrs["feasible"] else "OVER"
            print(
                f"  Trial {trial.number:2d}/{n_trials} [{tag}] "
                f"model={trial.user_attrs['model_key']:13s} | "
                f"Train={trial.user_attrs['train_rmse']:.4f} | "
                f"Val={trial.user_attrs['val_rmse']:.4f} | "
                f"Gap={trial.user_attrs['gap']:+.4f} "
                f"({trial.user_attrs['rel_gap_pct']:+.1f}%)",
                flush=True,
            )

    study.optimize(objective, n_trials=n_trials, callbacks=[_log_trial])

    all_feasible_ranked = select_top_distinct_feasible_models(study.trials, top_k=len(active_keys))
    top_models = all_feasible_ranked[:top_k]

    per_model_counts = {
        k: {
            "total_trials": sum(
                1 for t in study.trials if t.user_attrs.get("model_key") == k
            ),
            "feasible_trials": sum(
                1
                for t in study.trials
                if t.user_attrs.get("model_key") == k and t.user_attrs.get("feasible", False)
            ),
        }
        for k in active_keys
    }

    verified = _verify_top_models_and_ensemble_5fold(
        top_models,
        X,
        y,
        n_splits=verify_splits,
        random_state=random_state,
        max_rel_gap=max_rel_gap,
    )

    report: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "dual_model_search_rel15_constrained_cv",
        "protocol": {
            "n_train_rows": len(X),
            "test_set_accessed": False,
            "model_registry": {k: MODEL_REGISTRY[k].name for k in active_keys},
            "n_trials": n_trials,
            "search_splits": search_splits,
            "verify_splits": verify_splits,
            "max_rel_gap": max_rel_gap,
            "random_state": random_state,
        },
        "search_summary": {
            "total_feasible_trials": sum(
                1 for t in study.trials if t.user_attrs.get("feasible", False)
            ),
            "per_model_trial_counts": per_model_counts,
            "best_feasible_per_model": all_feasible_ranked,
        },
        "top_selected_models": top_models,
        "verified_5fold_cv": verified,
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    if output_path is not None:
        save_cv_summary(report, output_path)
    return report


def main() -> None:
    report = run_dual_model_search_cv()
    pct = int(round(report["protocol"]["max_rel_gap"] * 100))
    print(
        f"\n=== Constrained Dual Search Complete (|Val - Train| / Val <= {pct}%, 0% Test) ===",
        flush=True,
    )
    print(
        f"Feasible trials: {report['search_summary']['total_feasible_trials']}/"
        f"{report['protocol']['n_trials']}",
        flush=True,
    )
    print("\nBest feasible trial per model family:", flush=True)
    for item in report["search_summary"]["best_feasible_per_model"]:
        print(
            f"  {item['model_key']:13s} | Train={item['search_train_rmse']:.4f} "
            f"| Val={item['search_val_rmse']:.4f} | Gap={item['search_gap']:+.4f} "
            f"({item['search_rel_gap_pct']:+.1f}%) (Trial #{item['trial_number']})",
            flush=True,
        )
    v5 = report["verified_5fold_cv"]
    print("\nTop 3 Models + Ensemble Verified on Full 5-Fold CV:", flush=True)
    for k, m in v5["individual_models"].items():
        print(
            f"  {k:13s} | Train={m['train_rmse_mean']:.4f} | Val={m['val_rmse_mean']:.4f} "
            f"+/- {m['val_rmse_std']:.4f} | Gap={m['gap_val_minus_train']:+.4f} "
            f"({m['rel_gap_pct']:+.1f}%) | MAE={m['val_mae_mean']:.4f} | R2={m['val_r2_mean']:.4f}",
            flush=True,
        )
    ens = v5["equal_ensemble"]
    if ens is not None:
        print(
            f"  ENSEMBLE (3m) | Train={ens['train_rmse_mean']:.4f} "
            f"| Val={ens['val_rmse_mean']:.4f} +/- {ens['val_rmse_std']:.4f} "
            f"| Gap={ens['gap_val_minus_train']:+.4f} ({ens['rel_gap_pct']:+.1f}%) "
            f"| MAE={ens['val_mae_mean']:.4f} | R2={ens['val_r2_mean']:.4f}",
            flush=True,
        )
    print(f"\nSaved report: {DEFAULT_OUTPUT_PATH} ({report['total_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
