from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hotel_booking.regression.models_v2.catboost_tuned import (
    CATBOOST_TUNED_PARAMS,
    build_catboost_tuned_pipeline,
    run_catboost_tuned_cv,
)
from hotel_booking.regression.models_v2.hgbr_tuned import (
    HGBR_TUNED_PARAMS,
    build_hgbr_tuned_pipeline,
    run_hgbr_tuned_cv,
)
from hotel_booking.regression.models_v2.lightgbm_tuned import (
    LIGHTGBM_TUNED_PARAMS,
    build_lightgbm_tuned_pipeline,
    run_lightgbm_tuned_cv,
)
from hotel_booking.regression.models_v2.xgboost_tuned import (
    XGBOOST_TUNED_PARAMS,
    build_xgboost_tuned_pipeline,
    run_xgboost_tuned_cv,
)


def _make_synthetic_v2_df(n_rows: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-07-01", periods=790, freq="D")
    chosen = rng.choice(dates, size=n_rows, replace=True)
    return pd.DataFrame(
        {
            "date": pd.to_datetime(chosen).strftime("%Y-%m-%d"),
            "LeadTime": rng.integers(0, 180, size=n_rows),
            "StaysInWeekendNights": rng.integers(0, 3, size=n_rows),
            "StaysInWeekNights": rng.integers(1, 5, size=n_rows),
            "Adults": rng.integers(1, 4, size=n_rows),
            "Children": rng.integers(0, 3, size=n_rows),
            "Babies": rng.integers(0, 2, size=n_rows),
            "PreviousCancellations": rng.integers(0, 2, size=n_rows),
            "PreviousBookingsNotCanceled": rng.integers(0, 3, size=n_rows),
            "Meal": rng.choice(["BB", "HB", "SC"], size=n_rows),
            "MarketSegment": rng.choice(["Online TA", "Offline TA/TO", "Direct"], size=n_rows),
            "IsRepeatedGuest": rng.integers(0, 2, size=n_rows),
            "ReservedRoomType": rng.choice(["A", "D", "E"], size=n_rows),
            "Agent": rng.choice([0, 9, 14, 240], size=n_rows),
            "CustomerType": rng.choice(["Transient", "Transient-Party"], size=n_rows),
            "ADR": rng.uniform(60.0, 210.0, size=n_rows).round(2),
        }
    )


def test_tuned_pipelines_accept_custom_params() -> None:
    hgbr_pipe = build_hgbr_tuned_pipeline({"max_iter": 250})
    assert hgbr_pipe.named_steps["model"].max_iter == 250
    assert hgbr_pipe.named_steps["model"].max_leaf_nodes == HGBR_TUNED_PARAMS["max_leaf_nodes"]

    xgb_pipe = build_xgboost_tuned_pipeline({"n_estimators": 500})
    assert xgb_pipe.named_steps["model"].n_estimators == 500
    assert xgb_pipe.named_steps["model"].max_depth == XGBOOST_TUNED_PARAMS["max_depth"]

    lgb_pipe = build_lightgbm_tuned_pipeline({"n_estimators": 300})
    assert lgb_pipe.named_steps["model"].n_estimators == 300
    assert lgb_pipe.named_steps["model"].num_leaves == LIGHTGBM_TUNED_PARAMS["num_leaves"]

    cb_pipe = build_catboost_tuned_pipeline({"iterations": 250})
    assert cb_pipe.named_steps["model"].get_param("iterations") == 250
    assert cb_pipe.named_steps["model"].get_param("depth") == CATBOOST_TUNED_PARAMS["depth"]


def test_standalone_tuned_cv_runners_smoke(tmp_path: Path) -> None:
    df = _make_synthetic_v2_df(n_rows=70, seed=13)
    csv_path = tmp_path / "synthetic_v2_train.csv"
    df.to_csv(csv_path, index=False)

    hgbr_res = run_hgbr_tuned_cv(
        train_path=csv_path,
        params={"max_iter": 15, "min_samples_leaf": 5},
        n_splits=2,
        output_path=tmp_path / "hgbr.json",
    )
    xgb_res = run_xgboost_tuned_cv(
        train_path=csv_path,
        params={"n_estimators": 15},
        n_splits=2,
        output_path=tmp_path / "xgb.json",
    )
    lgb_res = run_lightgbm_tuned_cv(
        train_path=csv_path,
        params={"n_estimators": 15, "min_child_samples": 5},
        n_splits=2,
        output_path=tmp_path / "lgb.json",
    )
    cb_res = run_catboost_tuned_cv(
        train_path=csv_path,
        params={"iterations": 15},
        n_splits=2,
        output_path=tmp_path / "cb.json",
    )

    for res in (hgbr_res, xgb_res, lgb_res, cb_res):
        assert res["stage"] == "tuned_cv_eval"
        assert res["cv_protocol"]["test_set_accessed"] is False
        assert res["metrics"]["val_rmse_mean"] > 0.0
