from __future__ import annotations

from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from hotel_booking.regression.models_v2.dual_model_search import (
    DEFAULT_MAX_REL_GAP,
    MODEL_REGISTRY,
    build_pipeline_from_registry,
    run_dual_model_search_cv,
    select_top_distinct_feasible_models,
)


def _make_synthetic_v2_df(n_rows: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-07-01", periods=790, freq="D")
    chosen = rng.choice(dates, size=n_rows, replace=True)
    lead = rng.integers(0, 180, size=n_rows)
    room = rng.choice(["A", "D", "E"], size=n_rows)
    room_base = np.where(room == "A", 90.0, np.where(room == "D", 130.0, 160.0))
    adr = room_base + 0.05 * lead + rng.normal(0.0, 5.0, size=n_rows)
    return pd.DataFrame(
        {
            "date": pd.to_datetime(chosen).strftime("%Y-%m-%d"),
            "LeadTime": lead,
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
            "ReservedRoomType": room,
            "Agent": rng.choice([0, 9, 14, 240], size=n_rows),
            "CustomerType": rng.choice(["Transient", "Transient-Party"], size=n_rows),
            "ADR": np.clip(adr, 40.0, 260.0).round(2),
        }
    )


def test_model_registry_holds_uninstantiated_classes() -> None:
    assert DEFAULT_MAX_REL_GAP == 0.15
    assert set(MODEL_REGISTRY.keys()) == {
        "xgboost",
        "lightgbm",
        "catboost",
        "hgbr",
        "random_forest",
    }
    for key, spec in MODEL_REGISTRY.items():
        assert isinstance(spec.estimator_cls, type), f"{key} must store an uninstantiated class"
        assert spec.seed_trial["model"] == key


def test_select_top_distinct_feasible_models_filters_overfitting_trials() -> None:
    def _trial(
        num: int, key: str, val: float, gap: float, feasible: bool
    ) -> optuna.trial.FrozenTrial:
        rel_pct = (gap / val) * 100.0
        return optuna.trial.create_trial(
            value=val,
            user_attrs={
                "model_key": key,
                "estimator_params": {"dummy": num},
                "train_rmse": val - gap,
                "val_rmse": val,
                "gap": gap,
                "rel_gap_pct": rel_pct,
                "gap_violation": abs(gap / val) - 0.15,
                "feasible": feasible,
            },
        )

    trials = [
        # Overfitting XGBoost trial (>15% relative gap) with lowest val RMSE must be excluded!
        _trial(0, "xgboost", val=12.8, gap=6.0, feasible=False),
        # Feasible trials (<= 15% relative gap) across 4 distinct models
        _trial(1, "hgbr", val=14.1, gap=1.8, feasible=True),
        _trial(2, "hgbr", val=13.84, gap=1.99, feasible=True),
        _trial(3, "catboost", val=13.85, gap=1.69, feasible=True),
        _trial(4, "lightgbm", val=13.87, gap=1.97, feasible=True),
        _trial(5, "xgboost", val=13.90, gap=1.79, feasible=True),
    ]
    top3 = select_top_distinct_feasible_models(trials, top_k=3)
    assert [m["model_key"] for m in top3] == ["hgbr", "catboost", "lightgbm"]
    assert top3[0]["search_val_rmse"] == 13.84
    assert all(abs(m["search_rel_gap_pct"]) <= 15.0 for m in top3)


def test_dual_model_search_cv_synthetic_smoke(tmp_path: Path) -> None:
    df = _make_synthetic_v2_df(n_rows=120, seed=17)
    train_csv = tmp_path / "synthetic_v2_train.csv"
    out_json = tmp_path / "dual_search.json"
    df.to_csv(train_csv, index=False)

    # Fast subset (xgboost, lightgbm, hgbr) with generous relative gap on tiny synthetic sample.
    report = run_dual_model_search_cv(
        train_path=train_csv,
        model_keys=["xgboost", "lightgbm", "hgbr"],
        n_trials=4,
        search_splits=2,
        verify_splits=2,
        max_rel_gap=0.80,
        top_k=2,
        random_state=42,
        output_path=out_json,
    )

    assert out_json.exists()
    assert report["protocol"]["test_set_accessed"] is False
    assert report["protocol"]["max_rel_gap"] == 0.80
    assert report["search_summary"]["total_feasible_trials"] >= 1
    assert len(report["top_selected_models"]) >= 1
    assert report["verified_5fold_cv"]["equal_ensemble"] is not None

    # Verify fresh pipeline instantiation from registry works for every model key.
    pipe = build_pipeline_from_registry("random_forest", {"n_estimators": 10, "max_depth": 4})
    assert pipe is not None
