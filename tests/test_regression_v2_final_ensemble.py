from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hotel_booking.regression.models_v2.final_ensemble import (
    LOCKED_MODEL_WEIGHTS,
    TUNED_CATBOOST_PARAMS,
    TUNED_HGBR_PARAMS,
    TUNED_LIGHTGBM_PARAMS,
    V2FinalEnsemble,
    evaluate_final_test_once,
    predict_final_adr,
)
from hotel_booking.regression.preprocessing_v2 import extract_v2_xy


def _make_synthetic_v2_df(n_rows: int = 90, seed: int = 42) -> pd.DataFrame:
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


def test_final_ensemble_equal_average_and_zero_rule() -> None:
    df = _make_synthetic_v2_df(n_rows=70, seed=11)
    X, y = extract_v2_xy(df)

    fast_hgbr = {**TUNED_HGBR_PARAMS, "max_iter": 15, "min_samples_leaf": 5}
    fast_cb = {**TUNED_CATBOOST_PARAMS, "iterations": 15}
    fast_lgb = {**TUNED_LIGHTGBM_PARAMS, "n_estimators": 15, "min_child_samples": 5}

    model = V2FinalEnsemble(
        hgbr_params=fast_hgbr,
        cb_params=fast_cb,
        lgb_params=fast_lgb,
    ).fit(X.iloc[:55], y.iloc[:55])

    X_eval = X.iloc[55:60].copy().reset_index(drop=True)
    parts = model.predict_components(X_eval)
    ens_pred = model.predict(X_eval)
    expected = (parts["hgbr"] + parts["catboost"] + parts["lightgbm"]) / 3.0
    np.testing.assert_allclose(ens_pred, expected, rtol=1e-7)
    assert set(LOCKED_MODEL_WEIGHTS.keys()) == {"hgbr", "catboost", "lightgbm"}
    assert sum(LOCKED_MODEL_WEIGHTS.values()) == pytest.approx(1.0)

    X_eval.loc[0, "MarketSegment"] = "Complementary"
    X_eval.loc[1, "StaysInWeekendNights"] = 0
    X_eval.loc[1, "StaysInWeekNights"] = 0
    X_eval.loc[2, "MarketSegment"] = "Online TA"
    hybrid = predict_final_adr(X_eval, model)
    assert hybrid[0] == 0.0
    assert hybrid[1] == 0.0
    assert hybrid[2] > 0.0


def test_evaluate_final_test_once_synthetic_smoke(tmp_path: Path) -> None:
    train_df = _make_synthetic_v2_df(n_rows=70, seed=21)
    test_df = _make_synthetic_v2_df(n_rows=25, seed=22)
    train_csv = tmp_path / "synthetic_v2_train.csv"
    test_csv = tmp_path / "synthetic_v2_holdout.csv"
    out_json = tmp_path / "final_test_eval.json"
    out_preds = tmp_path / "final_test_preds.csv"
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    fast_hgbr = {**TUNED_HGBR_PARAMS, "max_iter": 15, "min_samples_leaf": 5}
    fast_cb = {**TUNED_CATBOOST_PARAMS, "iterations": 15}
    fast_lgb = {**TUNED_LIGHTGBM_PARAMS, "n_estimators": 15, "min_child_samples": 5}

    report = evaluate_final_test_once(
        train_path=train_csv,
        test_path=test_csv,
        hgbr_params=fast_hgbr,
        cb_params=fast_cb,
        lgb_params=fast_lgb,
        output_path=out_json,
        predictions_output_path=out_preds,
    )

    assert out_json.exists()
    assert out_preds.exists()
    assert report["locked_ensemble"]["n_train_rows"] == 70
    assert report["locked_ensemble"]["n_test_rows"] == 25
    assert set(report["individual_models_test"].keys()) == {"hgbr", "catboost", "lightgbm"}
    assert report["ensemble_test"]["rmse"] > 0.0
    assert "rel_gap_test_pct" in report["ensemble_test"]
    assert report["ensemble_test_with_zero_rule"]["rmse"] > 0.0
