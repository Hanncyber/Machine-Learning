from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hotel_booking.regression.models_v2.catboost_tuned import CATBOOST_TUNED_PARAMS
from hotel_booking.regression.models_v2.hgbr_tuned import HGBR_TUNED_PARAMS
from hotel_booking.regression.models_v2.lightgbm_tuned import LIGHTGBM_TUNED_PARAMS
from hotel_booking.regression.models_v2.pca_evaluation import (
    V2FullOHEPCAPreprocessor,
    V2NumericPCAPreprocessor,
    compute_pca_variance_profile,
    run_pca_comparison_cv,
)
from hotel_booking.regression.preprocessing_v2 import (
    V2_CATEGORICAL_FEATURES,
    extract_v2_xy,
)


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


def test_pca_preprocessors_are_fold_local_and_preserve_categories() -> None:
    df = _make_synthetic_v2_df(n_rows=80, seed=7)
    X, _ = extract_v2_xy(df)
    X_tr, X_val = X.iloc[:60], X.iloc[60:]

    num_pca = V2NumericPCAPreprocessor(n_components=0.95, cat_mode="native_cat").fit(X_tr)
    Z_val = num_pca.transform(X_val)
    assert num_pca.n_pca_components_ < 16
    assert Z_val.shape == (20, num_pca.n_pca_components_ + len(V2_CATEGORICAL_FEATURES))
    for col in V2_CATEGORICAL_FEATURES:
        assert isinstance(Z_val[col].dtype, pd.CategoricalDtype)

    ohe_pca = V2FullOHEPCAPreprocessor(n_components=0.95, min_frequency=5).fit(X_tr)
    Z_ohe_val = ohe_pca.transform(X_val)
    assert Z_ohe_val.shape == (20, ohe_pca.n_pca_components_)
    assert np.isfinite(Z_ohe_val).all()

    profile = compute_pca_variance_profile(X_tr)
    assert profile["numeric_16"]["components_for_95pct"] <= 16
    assert profile["full_ohe"]["components_for_95pct"] <= profile["full_ohe"]["n_input_features"]


def test_run_pca_comparison_cv_synthetic_smoke(tmp_path: Path) -> None:
    df = _make_synthetic_v2_df(n_rows=80, seed=19)
    train_csv = tmp_path / "synthetic_v2_train.csv"
    out_json = tmp_path / "pca_eval.json"
    df.to_csv(train_csv, index=False)

    fast_hgbr = {**HGBR_TUNED_PARAMS, "max_iter": 15, "min_samples_leaf": 5}
    fast_cb = {**CATBOOST_TUNED_PARAMS, "iterations": 15}
    fast_lgb = {**LIGHTGBM_TUNED_PARAMS, "n_estimators": 15, "min_child_samples": 5}

    report = run_pca_comparison_cv(
        train_path=train_csv,
        n_splits=2,
        random_state=42,
        variance_threshold=0.95,
        hgbr_params=fast_hgbr,
        cb_params=fast_cb,
        lgb_params=fast_lgb,
        output_path=out_json,
    )

    assert out_json.exists()
    assert report["protocol"]["test_set_accessed"] is False
    assert report["protocol"]["fold_local_scaler_and_pca"] is True
    assert "no_pca_ensemble_3m" in report["results"]
    assert "num_pca_ensemble_3m" in report["results"]
    assert "ohe_pca_ridge" in report["results"]
    assert isinstance(report["decision"]["keep_pca_in_final_pipeline"], bool)
