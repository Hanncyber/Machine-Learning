from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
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
    run_v2_cv,
    save_cv_summary,
)
from hotel_booking.regression.preprocessing_v2 import (  # noqa: E402
    build_v2_native_categorical_preprocessor,
    predict_adr_with_zero_rule,
)

MODEL_NAME = "XGBRegressor (Tuned, Native Cat)"
DEFAULT_OUTPUT_PATH = V2_MODEL_RESULTS_DIR / "xgboost_tuned_eval_cv.json"

XGBOOST_TUNED_PARAMS: dict[str, Any] = {
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "enable_categorical": True,
    "n_estimators": 1000,
    "learning_rate": 0.03,
    "max_depth": 6,
    "min_child_weight": 35.0,
    "subsample": 0.75,
    "colsample_bytree": 0.55,
    "reg_lambda": 30.0,
    "reg_alpha": 3.0,
    "gamma": 1.0,
    "max_cat_to_onehot": 12,
    "max_cat_threshold": 32,
    "random_state": DEFAULT_RANDOM_STATE,
    "n_jobs": -1,
}


def build_xgboost_tuned_pipeline(
    params: dict[str, Any] | None = None,
) -> Pipeline:
    """Return an unfitted V2 tuned XGBoost pipeline using ``XGBRegressor(**params)``."""
    effective_params = dict(XGBOOST_TUNED_PARAMS)
    if params:
        effective_params.update(params)
    model = XGBRegressor(**effective_params)
    return Pipeline(
        [
            ("preprocessor", build_v2_native_categorical_preprocessor()),
            ("model", model),
        ]
    )


def predict_xgboost_tuned_adr(X: pd.DataFrame, fitted_pipeline: Pipeline) -> np.ndarray:
    """Predict ADR using the hybrid business rule (Complementary / 0-night -> 0.0, else XGB)."""
    return predict_adr_with_zero_rule(X, fitted_pipeline)


def run_xgboost_tuned_cv(
    train_path: Path = V2_TRAIN_PATH,
    *,
    params: dict[str, Any] | None = None,
    n_splits: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
    output_path: Path | None = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Run 5-fold KFold CV for tuned XGBoost strictly on the V2 training split."""
    effective_params = dict(XGBOOST_TUNED_PARAMS)
    if params:
        effective_params.update(params)

    X, y = load_v2_train_xy(train_path)
    summary = run_v2_cv(
        lambda: build_xgboost_tuned_pipeline(effective_params),
        X,
        y,
        model_name=MODEL_NAME,
        model_params=effective_params,
        n_splits=n_splits,
        random_state=random_state,
    )
    summary["stage"] = "tuned_cv_eval"
    if output_path is not None:
        save_cv_summary(summary, output_path)
    return summary


if __name__ == "__main__":
    result = run_xgboost_tuned_cv()
    m = result["metrics"]
    print(
        f"{result['model']} (5-fold CV, n={result['cv_protocol']['n_train_rows']}):\n"
        f"  Train RMSE : {m['train_rmse_mean']:.4f}\n"
        f"  Val RMSE   : {m['val_rmse_mean']:.4f} +/- {m['val_rmse_std']:.4f} "
        f"(gap {m['overfit_gap_rmse']:.2f})\n"
        f"  Val MAE    : {m['val_mae_mean']:.4f} +/- {m['val_mae_std']:.4f}\n"
        f"  Val R2     : {m['val_r2_mean']:.4f} +/- {m['val_r2_std']:.4f}\n"
        f"  Total time : {m['total_seconds']:.2f}s\n"
        f"  Saved JSON : {DEFAULT_OUTPUT_PATH}"
    )
