from __future__ import annotations

import numpy as np
import pandas as pd

from hotel_booking.regression.models_v2.cv_utils import run_v2_cv
from hotel_booking.regression.models_v2.hgbr_baseline import (
    HGBR_BASELINE_PARAMS,
    build_hgbr_baseline_pipeline,
    predict_hgbr_adr,
)
from hotel_booking.regression.preprocessing_v2 import extract_v2_xy


def _make_synthetic_v2_df(n_rows: int = 120, seed: int = 42) -> pd.DataFrame:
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


def test_hgbr_baseline_pipeline_configuration() -> None:
    pipe = build_hgbr_baseline_pipeline()
    params = pipe.named_steps["model"].get_params()
    assert params["categorical_features"] == "from_dtype"
    assert params["random_state"] == 42


def test_hgbr_baseline_cv_and_hybrid_inference() -> None:
    df = _make_synthetic_v2_df(n_rows=100, seed=13)
    X, y = extract_v2_xy(df)

    summary = run_v2_cv(
        build_hgbr_baseline_pipeline,
        X,
        y,
        model_name="HistGradientBoostingRegressor",
        model_params=HGBR_BASELINE_PARAMS,
        n_splits=3,
        random_state=42,
    )
    assert summary["cv_protocol"]["n_splits"] == 3
    assert summary["cv_protocol"]["test_set_accessed"] is False
    assert len(summary["folds"]["val_rmse"]) == 3
    assert np.isfinite(summary["metrics"]["val_rmse_mean"])
    assert np.isfinite(summary["metrics"]["train_rmse_mean"])

    fitted = build_hgbr_baseline_pipeline().fit(X.iloc[:80], y.iloc[:80])
    X_pred = X.iloc[80:84].copy().reset_index(drop=True)
    X_pred.loc[0, "MarketSegment"] = "Complementary"
    X_pred.loc[1, "StaysInWeekendNights"] = 0
    X_pred.loc[1, "StaysInWeekNights"] = 0
    X_pred.loc[2, "MarketSegment"] = "Online TA"
    X_pred.loc[3, "MarketSegment"] = "Direct"

    preds = predict_hgbr_adr(X_pred, fitted)
    assert preds[0] == 0.0
    assert preds[1] == 0.0
    assert preds[2] > 0.0
    assert preds[3] > 0.0
