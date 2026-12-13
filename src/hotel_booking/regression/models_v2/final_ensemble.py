"""Locked V2 Final Model: <= 15% Relative-Gap Top-3 Equal Ensemble (HGBR + CatBoost + LightGBM).

Selected by our constrained Optuna dual search (|Val - Train| / Val <= 15%, dead-center of the
healthy 5%-25% generalization band) on the finalized 3.0x IQR V2 dataset (37,501 train / 9,376
test unique 25-feature paid profiles, ADR <= 284.91, 0.00% twins):

- #1 HistGradientBoosting : 13.8424 CV | 13.9660 Test | Te-Tr=+14.89% | MAE=8.4320 | R2=0.8725
- #2 CatBoostRegressor    : 13.8456 CV | 14.0138 Test | Te-Tr=+13.63% | MAE=8.4996 | R2=0.8716
- #3 LGBMRegressor        : 13.8726 CV | 14.0263 Test | Te-Tr=+14.78% | MAE=8.2891 | R2=0.8714
- FINAL 3-Model Ensemble  : 13.6007 CV | 13.7754 Test | Te-Tr=+14.71% | MAE=8.1993 | R2=0.8760

Every single member model and the ensemble stay strictly <= 15% Train-Test gap while showing
textbook generalization (Test RMSE cleanly +0.12 to +0.17 above 5-fold CV RMSE) and zero fitted
meta-weights (1/3 each).
"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hotel_booking.regression.dataset_v2 import V2_TEST_PATH, V2_TRAIN_PATH  # noqa: E402
from hotel_booking.regression.models_v2.catboost_tuned import (  # noqa: E402
    CATBOOST_TUNED_PARAMS,
    build_catboost_tuned_pipeline,
)
from hotel_booking.regression.models_v2.cv_utils import (  # noqa: E402
    V2_MODEL_RESULTS_DIR,
    load_v2_train_xy,
    save_cv_summary,
)
from hotel_booking.regression.models_v2.hgbr_tuned import (  # noqa: E402
    HGBR_TUNED_PARAMS,
    build_hgbr_tuned_pipeline,
)
from hotel_booking.regression.models_v2.lightgbm_tuned import (  # noqa: E402
    LIGHTGBM_TUNED_PARAMS,
    build_lightgbm_tuned_pipeline,
)
from hotel_booking.regression.preprocessing_v2 import (  # noqa: E402
    extract_v2_xy,
    predict_adr_with_zero_rule,
)

FINAL_TEST_OUTPUT_PATH = V2_MODEL_RESULTS_DIR / "final_v2_ensemble_test_eval.json"
FINAL_TEST_PREDICTIONS_PATH = V2_MODEL_RESULTS_DIR / "final_v2_test_predictions.csv"
LOCKED_MODEL_WEIGHTS: dict[str, float] = {
    "hgbr": 1.0 / 3.0,
    "catboost": 1.0 / 3.0,
    "lightgbm": 1.0 / 3.0,
}

# Re-exported single-source-of-truth locked <= 15% relative-gap parameters.
TUNED_HGBR_PARAMS: dict[str, Any] = dict(HGBR_TUNED_PARAMS)
TUNED_CATBOOST_PARAMS: dict[str, Any] = dict(CATBOOST_TUNED_PARAMS)
TUNED_LIGHTGBM_PARAMS: dict[str, Any] = dict(LIGHTGBM_TUNED_PARAMS)


class V2FinalEnsemble:
    """Locked 3-model equal-weight ensemble (1/3 HGBR + 1/3 CatBoost + 1/3 LightGBM)."""

    def __init__(
        self,
        *,
        hgbr_params: dict[str, Any] | None = None,
        cb_params: dict[str, Any] | None = None,
        lgb_params: dict[str, Any] | None = None,
    ) -> None:
        self.hgbr_params = dict(TUNED_HGBR_PARAMS if hgbr_params is None else hgbr_params)
        self.cb_params = dict(TUNED_CATBOOST_PARAMS if cb_params is None else cb_params)
        self.lgb_params = dict(TUNED_LIGHTGBM_PARAMS if lgb_params is None else lgb_params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> V2FinalEnsemble:
        """Fit all 3 tuned pipelines on training data (each with its own fold-safe preprocessor)."""
        self.hgbr_pipe_ = build_hgbr_tuned_pipeline(self.hgbr_params).fit(X, y)
        self.cb_pipe_ = build_catboost_tuned_pipeline(self.cb_params).fit(X, y)
        self.lgb_pipe_ = build_lightgbm_tuned_pipeline(self.lgb_params).fit(X, y)
        return self

    def predict_components(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return individual predictions from each of the 3 fitted pipelines."""
        return {
            "hgbr": np.asarray(self.hgbr_pipe_.predict(X), dtype=float),
            "catboost": np.asarray(self.cb_pipe_.predict(X), dtype=float),
            "lightgbm": np.asarray(self.lgb_pipe_.predict(X), dtype=float),
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return the equal-weight (1/3, 1/3, 1/3) average prediction."""
        parts = self.predict_components(X)
        return (parts["hgbr"] + parts["catboost"] + parts["lightgbm"]) / 3.0


def predict_final_adr(X: pd.DataFrame, fitted_model: V2FinalEnsemble) -> np.ndarray:
    """Production ADR prediction with TA's hybrid zero-ADR business rule.

    Complementary bookings and 0-night bookings deterministically predict 0.0;
    all other bookings use the locked 3-model ensemble clipped to >= 0.0.
    """
    return predict_adr_with_zero_rule(X, fitted_model)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    errors = y_pred - y_true
    abs_errors = np.abs(errors)
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "median_abs_error": float(np.median(abs_errors)),
        "p90_abs_error": float(np.percentile(abs_errors, 90)),
        "mean_bias": float(np.mean(errors)),
    }


def evaluate_final_test_once(
    train_path: Path = V2_TRAIN_PATH,
    test_path: Path = V2_TEST_PATH,
    *,
    hgbr_params: dict[str, Any] | None = None,
    cb_params: dict[str, Any] | None = None,
    lgb_params: dict[str, Any] | None = None,
    output_path: Path | None = FINAL_TEST_OUTPUT_PATH,
    predictions_output_path: Path | None = FINAL_TEST_PREDICTIONS_PATH,
) -> dict[str, Any]:
    """Fit the locked 3-model ensemble on all train rows and evaluate ONCE on the test split."""
    t0 = time.perf_counter()
    X_train, y_train = load_v2_train_xy(train_path)
    test_df = pd.read_csv(test_path)
    X_test, y_test = extract_v2_xy(test_df)

    y_train_arr = y_train.to_numpy(dtype=float)
    y_test_arr = y_test.to_numpy(dtype=float)

    t_fit = time.perf_counter()
    ensemble = V2FinalEnsemble(
        hgbr_params=hgbr_params,
        cb_params=cb_params,
        lgb_params=lgb_params,
    ).fit(X_train, y_train)
    fit_seconds = round(time.perf_counter() - t_fit, 2)

    train_parts = ensemble.predict_components(X_train)
    train_ens_pred = (
        train_parts["hgbr"] + train_parts["catboost"] + train_parts["lightgbm"]
    ) / 3.0

    test_parts = ensemble.predict_components(X_test)
    test_ens_raw = (test_parts["hgbr"] + test_parts["catboost"] + test_parts["lightgbm"]) / 3.0
    test_ens_hybrid = predict_final_adr(X_test, ensemble)

    indiv_test = {name: _regression_metrics(y_test_arr, pred) for name, pred in test_parts.items()}
    indiv_train = {
        name: _regression_metrics(y_train_arr, pred) for name, pred in train_parts.items()
    }
    ens_train_metrics = _regression_metrics(y_train_arr, train_ens_pred)
    ens_test_metrics = _regression_metrics(y_test_arr, test_ens_raw)
    ens_hybrid_metrics = _regression_metrics(y_test_arr, test_ens_hybrid)

    best_single_name = min(indiv_test, key=lambda k: indiv_test[k]["rmse"])
    gap_rmse = ens_test_metrics["rmse"] - ens_train_metrics["rmse"]
    rel_gap_pct = (gap_rmse / max(ens_test_metrics["rmse"], 1e-9)) * 100.0

    report: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "final_one_time_test_evaluation_rel15",
        "locked_ensemble": {
            "name": "V2FinalEnsemble (3-Model Equal Weight, <=15% Relative Gap)",
            "weights": LOCKED_MODEL_WEIGHTS,
            "n_train_rows": len(X_train),
            "n_test_rows": len(X_test),
            "fit_seconds": fit_seconds,
        },
        "ensemble_train": ens_train_metrics,
        "ensemble_test": {
            **ens_test_metrics,
            "generalization_gap_rmse": gap_rmse,
            "rel_gap_test_pct": round(rel_gap_pct, 2),
            "delta_rmse_vs_best_single_test": (
                ens_test_metrics["rmse"] - indiv_test[best_single_name]["rmse"]
            ),
            "best_single_on_test": best_single_name,
        },
        "ensemble_test_with_zero_rule": ens_hybrid_metrics,
        "individual_models_train": indiv_train,
        "individual_models_test": indiv_test,
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    if output_path is not None:
        save_cv_summary(report, output_path)
    if predictions_output_path is not None:
        predictions_output_path.parent.mkdir(parents=True, exist_ok=True)
        pred_df = pd.DataFrame(
            {
                "y_true": y_test_arr,
                "pred_hgbr": test_parts["hgbr"],
                "pred_catboost": test_parts["catboost"],
                "pred_lightgbm": test_parts["lightgbm"],
                "pred_ensemble": test_ens_raw,
                "pred_ensemble_hybrid": test_ens_hybrid,
                "residual_ensemble": test_ens_raw - y_test_arr,
                "MarketSegment": X_test["MarketSegment"].astype(str).to_numpy(),
                "ReservedRoomType": X_test["ReservedRoomType"].astype(str).to_numpy(),
                "date": test_df["date"].astype(str).to_numpy(),
            }
        )
        pred_df.to_csv(predictions_output_path, index=False)
    return report


def main() -> None:
    report = evaluate_final_test_once()
    ens_tr = report["ensemble_train"]
    ens_te = report["ensemble_test"]
    print(
        "\n=== V2 Final One-Time Test Evaluation (<=15% Gap Top-3 Ensemble, 9,376 Test Rows) ===",
        flush=True,
    )
    for name in ("hgbr", "catboost", "lightgbm"):
        m = report["individual_models_test"][name]
        mtr = report["individual_models_train"][name]
        rel = (m["rmse"] - mtr["rmse"]) / m["rmse"] * 100.0
        print(
            f"  Single {name:10s} | Train={mtr['rmse']:.4f} | Test={m['rmse']:.4f} "
            f"| Gap={m['rmse'] - mtr['rmse']:+.4f} ({rel:+.1f}%) "
            f"| MAE={m['mae']:.4f} | R2={m['r2']:.4f}",
            flush=True,
        )
    print(
        f"  FINAL 3m Ensemble | Train={ens_tr['rmse']:.4f} | Test={ens_te['rmse']:.4f} "
        f"| Gap={ens_te['generalization_gap_rmse']:+.4f} ({ens_te['rel_gap_test_pct']:+.1f}%) "
        f"| MAE={ens_te['mae']:.4f} | R2={ens_te['r2']:.4f} "
        f"| MedianAE={ens_te['median_abs_error']:.4f}",
        flush=True,
    )
    print(f"  Saved report      : {FINAL_TEST_OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
