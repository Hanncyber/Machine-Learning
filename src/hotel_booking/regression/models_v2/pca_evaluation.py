"""Leak-free PCA dimensionality-reduction evaluation (With vs. Without PCA, CV-only).

Evaluates Principal Component Analysis (PCA) strictly inside 5-fold training CV on
``regression_v2_train.csv`` (0% held-out test access), comparing two fold-local PCA designs
against our finalized 25-feature V2 pipeline:

1. **Numeric PCA (95% variance, keeping 9 native categoricals intact):**
   Fits ``StandardScaler -> PCA(n_components=0.95)`` strictly on each fold's 16 numeric
   features while preserving the 9 categorical columns so native-categorical boosters
   (``HGBR``, ``CatBoost``, ``LightGBM``) can still split categories natively.
2. **Full-Feature OHE PCA (95% variance on all 145 OHE features):**
   Fits ``V2OHEPreprocessor -> StandardScaler -> PCA(n_components=0.95)`` strictly inside
   each training fold, compressing all 145 sparse OHE features into dense principal
   components (evaluated on ``HGBR``, ``LightGBM``, and linear ``Ridge``).

Every ``StandardScaler`` and ``PCA`` transformer is fitted strictly inside each CV training
fold to guarantee zero data leakage.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hotel_booking.regression.dataset_v2 import V2_TRAIN_PATH  # noqa: E402
from hotel_booking.regression.models_v2.catboost_tuned import (  # noqa: E402
    CATBOOST_TUNED_PARAMS,
)
from hotel_booking.regression.models_v2.cv_utils import (  # noqa: E402
    DEFAULT_CV_FOLDS,
    DEFAULT_RANDOM_STATE,
    V2_MODEL_RESULTS_DIR,
    load_v2_train_xy,
    save_cv_summary,
)
from hotel_booking.regression.models_v2.hgbr_tuned import HGBR_TUNED_PARAMS  # noqa: E402
from hotel_booking.regression.models_v2.lightgbm_tuned import (  # noqa: E402
    LIGHTGBM_TUNED_PARAMS,
)
from hotel_booking.regression.preprocessing_v2 import (  # noqa: E402
    V2_CATEGORICAL_FEATURES,
    V2_NUMERIC_FEATURES,
    V2CatBoostPreprocessor,
    V2NativeCategoricalPreprocessor,
    build_v2_ohe_preprocessor,
)

DEFAULT_OUTPUT_PATH = V2_MODEL_RESULTS_DIR / "pca_evaluation_cv.json"


def _to_dense(matrix: Any) -> np.ndarray:
    """Convert a sparse matrix or ndarray cleanly to a dense float64 ndarray."""
    return np.asarray(matrix.toarray() if hasattr(matrix, "toarray") else matrix, dtype=float)


class V2NumericPCAPreprocessor(BaseEstimator, TransformerMixin):
    """Fold-local V2 preprocessor applying StandardScaler + PCA to the 16 numeric features only.

    Preserves all 9 categorical features in either pandas ``CategoricalDtype`` (for HGBR /
    LightGBM / XGBoost) or plain Python ``str`` (for CatBoost).
    """

    def __init__(
        self,
        n_components: float | int = 0.95,
        *,
        cat_mode: str = "native_cat",
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self.n_components = n_components
        self.cat_mode = cat_mode
        self.random_state = random_state

    def _make_base_preprocessor(self) -> BaseEstimator:
        if self.cat_mode == "native_cat":
            return V2NativeCategoricalPreprocessor()
        if self.cat_mode == "catboost":
            return V2CatBoostPreprocessor()
        raise ValueError(f"Unsupported cat_mode={self.cat_mode!r}; use 'native_cat' or 'catboost'.")

    def fit(self, X: pd.DataFrame, y: Any = None) -> V2NumericPCAPreprocessor:
        del y
        self.base_prep_ = self._make_base_preprocessor().fit(X)
        base_df = self.base_prep_.transform(X)
        num_vals = base_df[V2_NUMERIC_FEATURES].to_numpy(dtype=float)

        self.scaler_ = StandardScaler().fit(num_vals)
        scaled = self.scaler_.transform(num_vals)
        self.pca_ = PCA(
            n_components=self.n_components,
            svd_solver="full",
            random_state=self.random_state,
        ).fit(scaled)
        self.n_pca_components_ = int(self.pca_.n_components_)
        self.pc_columns_ = [f"PC{i}" for i in range(1, self.n_pca_components_ + 1)]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["base_prep_", "scaler_", "pca_", "pc_columns_"])
        base_df = self.base_prep_.transform(X)
        num_vals = base_df[V2_NUMERIC_FEATURES].to_numpy(dtype=float)
        pcs = self.pca_.transform(self.scaler_.transform(num_vals))
        pc_df = pd.DataFrame(pcs, columns=self.pc_columns_, index=base_df.index)
        cat_df = base_df[V2_CATEGORICAL_FEATURES].copy()
        return pd.concat([pc_df, cat_df], axis=1)


class V2FullOHEPCAPreprocessor(BaseEstimator, TransformerMixin):
    """Fold-local V2 preprocessor applying OHE -> StandardScaler -> PCA across all 145 features."""

    def __init__(
        self,
        n_components: float | int = 0.95,
        *,
        min_frequency: int = 10,
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self.n_components = n_components
        self.min_frequency = min_frequency
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> V2FullOHEPCAPreprocessor:
        del y
        self.ohe_prep_ = build_v2_ohe_preprocessor(min_frequency=self.min_frequency).fit(X)
        dense = _to_dense(self.ohe_prep_.transform(X))
        self.n_input_features_ = int(dense.shape[1])

        self.scaler_ = StandardScaler().fit(dense)
        scaled = self.scaler_.transform(dense)
        self.pca_ = PCA(
            n_components=self.n_components,
            svd_solver="full",
            random_state=self.random_state,
        ).fit(scaled)
        self.n_pca_components_ = int(self.pca_.n_components_)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, ["ohe_prep_", "scaler_", "pca_"])
        dense = _to_dense(self.ohe_prep_.transform(X))
        return np.asarray(self.pca_.transform(self.scaler_.transform(dense)), dtype=float)


def compute_pca_variance_profile(X_train: pd.DataFrame) -> dict[str, Any]:
    """Compute cumulative explained variance on training data for 16 numeric & 145 OHE features."""
    base_nat = V2NativeCategoricalPreprocessor().fit_transform(X_train)
    num_scaled = StandardScaler().fit_transform(base_nat[V2_NUMERIC_FEATURES].to_numpy(dtype=float))
    pca_num = PCA(svd_solver="full").fit(num_scaled)
    cum_num = np.cumsum(pca_num.explained_variance_ratio_)

    ohe_dense = _to_dense(build_v2_ohe_preprocessor(min_frequency=10).fit_transform(X_train))
    ohe_scaled = StandardScaler().fit_transform(ohe_dense)
    pca_ohe = PCA(svd_solver="full").fit(ohe_scaled)
    cum_ohe = np.cumsum(pca_ohe.explained_variance_ratio_)

    def _k_for(cum: np.ndarray, thr: float) -> int:
        return int(np.searchsorted(cum, thr) + 1)

    return {
        "numeric_16": {
            "n_input_features": len(V2_NUMERIC_FEATURES),
            "explained_variance_ratio": [
                round(float(v), 5) for v in pca_num.explained_variance_ratio_
            ],
            "cumulative_variance": [round(float(v), 5) for v in cum_num],
            "components_for_80pct": _k_for(cum_num, 0.80),
            "components_for_90pct": _k_for(cum_num, 0.90),
            "components_for_95pct": _k_for(cum_num, 0.95),
            "components_for_99pct": _k_for(cum_num, 0.99),
        },
        "full_ohe": {
            "n_input_features": int(ohe_dense.shape[1]),
            "cumulative_variance": [round(float(v), 5) for v in cum_ohe],
            "components_for_80pct": _k_for(cum_ohe, 0.80),
            "components_for_90pct": _k_for(cum_ohe, 0.90),
            "components_for_95pct": _k_for(cum_ohe, 0.95),
            "components_for_99pct": _k_for(cum_ohe, 0.99),
        },
    }


def _summarize_cv_preds(
    tr_rmses: list[float],
    val_rmses: list[float],
    val_maes: list[float],
    val_r2s: list[float],
    avg_components: float | None = None,
) -> dict[str, Any]:
    tr_m = float(np.mean(tr_rmses))
    va_m = float(np.mean(val_rmses))
    gap = va_m - tr_m
    rel_pct = (gap / max(va_m, 1e-9)) * 100.0
    out: dict[str, Any] = {
        "train_rmse_mean": round(tr_m, 4),
        "val_rmse_mean": round(va_m, 4),
        "val_rmse_std": round(float(np.std(val_rmses, ddof=1)) if len(val_rmses) > 1 else 0.0, 4),
        "gap_val_minus_train": round(gap, 4),
        "rel_gap_pct": round(rel_pct, 2),
        "val_mae_mean": round(float(np.mean(val_maes)), 4),
        "val_r2_mean": round(float(np.mean(val_r2s)), 4),
        "fold_val_rmse": [round(v, 4) for v in val_rmses],
    }
    if avg_components is not None:
        out["avg_pca_components"] = round(avg_components, 1)
    return out


def run_pca_comparison_cv(
    train_path: Path = V2_TRAIN_PATH,
    *,
    n_splits: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
    variance_threshold: float = 0.95,
    hgbr_params: dict[str, Any] | None = None,
    cb_params: dict[str, Any] | None = None,
    lgb_params: dict[str, Any] | None = None,
    output_path: Path | None = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Compare Without PCA vs. Numeric PCA (95%) vs. Full OHE PCA (95%) strictly on 5-fold CV."""
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor

    t0 = time.perf_counter()
    X, y = load_v2_train_xy(train_path)
    y_arr = y.to_numpy(dtype=float)

    eff_hgbr = dict(HGBR_TUNED_PARAMS if hgbr_params is None else hgbr_params)
    eff_cb = dict(CATBOOST_TUNED_PARAMS if cb_params is None else cb_params)
    eff_lgb = dict(LIGHTGBM_TUNED_PARAMS if lgb_params is None else lgb_params)

    # Full-OHE PCA outputs purely numeric arrays (no pandas categorical dtype).
    eff_hgbr_dense = {k: v for k, v in eff_hgbr.items() if k != "categorical_features"}

    variance_profile = compute_pca_variance_profile(X)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(kf.split(X))

    buckets: dict[str, dict[str, list[float]]] = {}
    for key in (
        "no_pca_hgbr",
        "no_pca_catboost",
        "no_pca_lightgbm",
        "no_pca_ensemble_3m",
        "no_pca_ridge",
        "num_pca_hgbr",
        "num_pca_catboost",
        "num_pca_lightgbm",
        "num_pca_ensemble_3m",
        "ohe_pca_hgbr",
        "ohe_pca_lightgbm",
        "ohe_pca_ridge",
    ):
        buckets[key] = {"tr": [], "val": [], "mae": [], "r2": []}

    num_pca_ks: list[int] = []
    ohe_pca_ks: list[int] = []

    def _record(
        key: str,
        y_tr_f: np.ndarray,
        p_tr: np.ndarray,
        y_val_f: np.ndarray,
        p_val: np.ndarray,
    ) -> None:
        buckets[key]["tr"].append(float(root_mean_squared_error(y_tr_f, p_tr)))
        buckets[key]["val"].append(float(root_mean_squared_error(y_val_f, p_val)))
        buckets[key]["mae"].append(float(mean_absolute_error(y_val_f, p_val)))
        buckets[key]["r2"].append(float(r2_score(y_val_f, p_val)))

    for fold_num, (tr_idx, val_idx) in enumerate(splits, start=1):
        tf = time.perf_counter()
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr_f, y_val_f = y_arr[tr_idx], y_arr[val_idx]

        # --- 1. WITHOUT PCA (Current Locked 25-Feature Pipeline) ---
        nat_prep = V2NativeCategoricalPreprocessor().fit(X_tr)
        Z_tr_nat, Z_val_nat = nat_prep.transform(X_tr), nat_prep.transform(X_val)
        cb_prep = V2CatBoostPreprocessor().fit(X_tr)
        Z_tr_cb, Z_val_cb = cb_prep.transform(X_tr), cb_prep.transform(X_val)

        m_hgbr = HistGradientBoostingRegressor(**eff_hgbr).fit(Z_tr_nat, y_tr_f)
        m_lgb = LGBMRegressor(**eff_lgb).fit(Z_tr_nat, y_tr_f)
        m_cb = CatBoostRegressor(**eff_cb).fit(Z_tr_cb, y_tr_f)

        tr_h = np.asarray(m_hgbr.predict(Z_tr_nat), dtype=float)
        va_h = np.asarray(m_hgbr.predict(Z_val_nat), dtype=float)
        tr_l = np.asarray(m_lgb.predict(Z_tr_nat), dtype=float)
        va_l = np.asarray(m_lgb.predict(Z_val_nat), dtype=float)
        tr_c = np.asarray(m_cb.predict(Z_tr_cb), dtype=float)
        va_c = np.asarray(m_cb.predict(Z_val_cb), dtype=float)
        _record("no_pca_hgbr", y_tr_f, tr_h, y_val_f, va_h)
        _record("no_pca_lightgbm", y_tr_f, tr_l, y_val_f, va_l)
        _record("no_pca_catboost", y_tr_f, tr_c, y_val_f, va_c)
        _record(
            "no_pca_ensemble_3m",
            y_tr_f,
            (tr_h + tr_l + tr_c) / 3.0,
            y_val_f,
            (va_h + va_l + va_c) / 3.0,
        )

        ridge_no_pca = Pipeline(
            [
                ("ohe", build_v2_ohe_preprocessor(min_frequency=10)),
                ("scale", StandardScaler(with_mean=False)),
                ("model", Ridge(alpha=10.0)),
            ]
        ).fit(X_tr, y_tr_f)
        _record(
            "no_pca_ridge",
            y_tr_f,
            np.asarray(ridge_no_pca.predict(X_tr), float),
            y_val_f,
            np.asarray(ridge_no_pca.predict(X_val), float),
        )

        # --- 2. NUMERIC PCA (95% variance on 16 numerics + 9 native categoricals) ---
        npca_nat = V2NumericPCAPreprocessor(
            n_components=variance_threshold, cat_mode="native_cat", random_state=random_state
        ).fit(X_tr)
        num_pca_ks.append(npca_nat.n_pca_components_)
        Z_tr_npca, Z_val_npca = npca_nat.transform(X_tr), npca_nat.transform(X_val)

        npca_cb = V2NumericPCAPreprocessor(
            n_components=variance_threshold, cat_mode="catboost", random_state=random_state
        ).fit(X_tr)
        Z_tr_npca_cb, Z_val_npca_cb = npca_cb.transform(X_tr), npca_cb.transform(X_val)

        p_hgbr = HistGradientBoostingRegressor(**eff_hgbr).fit(Z_tr_npca, y_tr_f)
        p_lgb = LGBMRegressor(**eff_lgb).fit(Z_tr_npca, y_tr_f)
        p_cb = CatBoostRegressor(**eff_cb).fit(Z_tr_npca_cb, y_tr_f)

        ptr_h = np.asarray(p_hgbr.predict(Z_tr_npca), dtype=float)
        pva_h = np.asarray(p_hgbr.predict(Z_val_npca), dtype=float)
        ptr_l = np.asarray(p_lgb.predict(Z_tr_npca), dtype=float)
        pva_l = np.asarray(p_lgb.predict(Z_val_npca), dtype=float)
        ptr_c = np.asarray(p_cb.predict(Z_tr_npca_cb), dtype=float)
        pva_c = np.asarray(p_cb.predict(Z_val_npca_cb), dtype=float)
        _record("num_pca_hgbr", y_tr_f, ptr_h, y_val_f, pva_h)
        _record("num_pca_lightgbm", y_tr_f, ptr_l, y_val_f, pva_l)
        _record("num_pca_catboost", y_tr_f, ptr_c, y_val_f, pva_c)
        _record(
            "num_pca_ensemble_3m",
            y_tr_f,
            (ptr_h + ptr_l + ptr_c) / 3.0,
            y_val_f,
            (pva_h + pva_l + pva_c) / 3.0,
        )

        # --- 3. FULL-FEATURE OHE PCA (95% variance on all 145 OHE features) ---
        opca = V2FullOHEPCAPreprocessor(
            n_components=variance_threshold, min_frequency=10, random_state=random_state
        ).fit(X_tr)
        ohe_pca_ks.append(opca.n_pca_components_)
        Z_tr_opca, Z_val_opca = opca.transform(X_tr), opca.transform(X_val)

        oh_hgbr = HistGradientBoostingRegressor(**eff_hgbr_dense).fit(Z_tr_opca, y_tr_f)
        oh_lgb = LGBMRegressor(**eff_lgb).fit(Z_tr_opca, y_tr_f)
        oh_ridge = Ridge(alpha=10.0).fit(Z_tr_opca, y_tr_f)
        _record(
            "ohe_pca_hgbr",
            y_tr_f,
            np.asarray(oh_hgbr.predict(Z_tr_opca), dtype=float),
            y_val_f,
            np.asarray(oh_hgbr.predict(Z_val_opca), dtype=float),
        )
        _record(
            "ohe_pca_lightgbm",
            y_tr_f,
            np.asarray(oh_lgb.predict(Z_tr_opca), dtype=float),
            y_val_f,
            np.asarray(oh_lgb.predict(Z_val_opca), dtype=float),
        )
        _record(
            "ohe_pca_ridge",
            y_tr_f,
            np.asarray(oh_ridge.predict(Z_tr_opca), dtype=float),
            y_val_f,
            np.asarray(oh_ridge.predict(Z_val_opca), dtype=float),
        )

        print(
            f"  PCA Fold {fold_num}/{n_splits} ({time.perf_counter() - tf:.1f}s) | "
            f"NoPCA Ens={buckets['no_pca_ensemble_3m']['val'][-1]:.4f} | "
            f"NumPCA({num_pca_ks[-1]} PCs) Ens={buckets['num_pca_ensemble_3m']['val'][-1]:.4f} | "
            f"OHE-PCA({ohe_pca_ks[-1]} PCs) HGBR={buckets['ohe_pca_hgbr']['val'][-1]:.4f}",
            flush=True,
        )

    avg_num_k = float(np.mean(num_pca_ks))
    avg_ohe_k = float(np.mean(ohe_pca_ks))

    results: dict[str, Any] = {}
    for key, vals in buckets.items():
        if key.startswith("num_pca_"):
            avg_k: float | None = avg_num_k
        elif key.startswith("ohe_pca_"):
            avg_k = avg_ohe_k
        else:
            avg_k = None
        results[key] = _summarize_cv_preds(vals["tr"], vals["val"], vals["mae"], vals["r2"], avg_k)

    no_pca_ens_rmse = results["no_pca_ensemble_3m"]["val_rmse_mean"]
    num_pca_ens_rmse = results["num_pca_ensemble_3m"]["val_rmse_mean"]
    pca_improves_ensemble = bool(num_pca_ens_rmse < no_pca_ens_rmse)

    report: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "pca_evaluation_cv_only",
        "protocol": {
            "n_train_rows": len(X),
            "n_splits": n_splits,
            "random_state": random_state,
            "variance_threshold": variance_threshold,
            "test_set_accessed": False,
            "fold_local_scaler_and_pca": True,
        },
        "variance_profile": variance_profile,
        "results": results,
        "decision": {
            "no_pca_ensemble_cv_rmse": no_pca_ens_rmse,
            "num_pca_ensemble_cv_rmse": num_pca_ens_rmse,
            "delta_rmse_num_pca_vs_no_pca": round(num_pca_ens_rmse - no_pca_ens_rmse, 4),
            "pca_improves_final_ensemble": pca_improves_ensemble,
            "keep_pca_in_final_pipeline": pca_improves_ensemble,
        },
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    if output_path is not None:
        save_cv_summary(report, output_path)
    return report


def main() -> None:
    report = run_pca_comparison_cv()
    r = report["results"]
    d = report["decision"]
    print("\n=== Leak-Free 5-Fold CV PCA Evaluation (0% Test Access) ===", flush=True)
    for key, m in r.items():
        extra = f" ({m['avg_pca_components']:.0f} PCs)" if "avg_pca_components" in m else ""
        print(
            f"  {key:22s}{extra:10s} | Train={m['train_rmse_mean']:.4f} "
            f"| Val={m['val_rmse_mean']:.4f} +/- {m['val_rmse_std']:.4f} "
            f"| Gap={m['rel_gap_pct']:+.1f}% | MAE={m['val_mae_mean']:.4f} "
            f"| R2={m['val_r2_mean']:.4f}",
            flush=True,
        )
    print(
        f"\nDecision: NumPCA vs NoPCA Ensemble Delta = {d['delta_rmse_num_pca_vs_no_pca']:+.4f} "
        f"-> keep_pca_in_final_pipeline = {d['keep_pca_in_final_pipeline']}",
        flush=True,
    )
    print(f"Saved report: {DEFAULT_OUTPUT_PATH} ({report['total_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
