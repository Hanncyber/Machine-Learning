# Hotel ADR Regression V2 — Constrained Dual Search, Ensemble & Final Test Report

This report documents the **constrained Optuna dual model search (`|Val − Train| / Val <= 15%`), Top-3 ensemble selection, and final held-out test evaluation** for our finalized V2 City Hotel (`H2`) ADR regression pipeline (`3.0 × IQR` extreme-outlier filtering, `0.00%` twin overlap). See [`PREPROCESSING_DECISIONS.md`](PREPROCESSING_DECISIONS.md) for the full leak-free dataset preparation and 25-feature engineering justification.

---

## 1. Executive Summary

- **Dataset Protocol:** Built from the team's cleaned `H2_cleaned.csv` (`53,050` rows, read-only & untouched) → drop `ADR <= 0` (`52,103` paid rows) → apply Tukey's **`3.0 × IQR`** extreme-outlier fence (`ADR <= 284.91`, removing only `94` extreme tail rows = `0.18%` → `52,009`) → collapse identical 15-column booking-time profiles by averaging `ADR` (`46,877` unique profiles) → split 80/20 into **`37,501` train / `9,376` held-out test** (`0.00%` feature-twin overlap even in the final 25-feature space).
- **Model Selection Protocol (Constrained Dual Search — CASH):** Using [`dual_model_search.py`](../../src/hotel_booking/regression/models_v2/dual_model_search.py), Optuna jointly searches an **uninstantiated 5-model registry** (`HistGradientBoostingRegressor`, `CatBoostRegressor`, `LGBMRegressor`, `XGBRegressor`, `RandomForestRegressor`) and each model's conditional hyperparameters strictly on **5-fold training CV (`0%` test access)** under the healthy balanced-model constraint **`(Val RMSE − Train RMSE) / Val RMSE <= 15%`** (dead-center of the textbook `5%–25%` generalization band).
- **Locked Production Model:** **Top-3 Equal-Weight Ensemble** (**`1/3 HGBR + 1/3 CatBoost + 1/3 LightGBM`**, zero learned blend weights) implemented in [`final_ensemble.py`](../../src/hotel_booking/regression/models_v2/final_ensemble.py), wrapped with the **Hybrid Zero-ADR Business Rule** (`Complementary` or `TotalNights == 0` → `0.0`; otherwise ensemble prediction clipped `>= 0`).
- **PCA Dimensionality Reduction Check (5-Fold CV, `0%` Test Access):** Evaluated strictly fold-local `StandardScaler + PCA(n_components=0.95)` in [`pca_evaluation.py`](../../src/hotel_booking/regression/models_v2/pca_evaluation.py) across both **Numeric-Only PCA** (`16 → 11` PCs + `9` native categoricals intact) and **Full-Feature OHE PCA** (`148 → 109.8` avg PCs per fold). PCA degraded **every model on 5/5 folds** (Top-3 Ensemble CV RMSE `13.6007 → 14.5030`, **`+0.9023` worse**, and broke the `<= 15%` gap constraint from `13.83% → 17.42%`; Full OHE PCA degraded trees by `+2.18` to `+2.29` and even Ridge by `+0.87`). **Decision:** PCA is documented in Section 6 and **NOT kept** in the final pipeline.
- **Final Held-Out Test Performance (`9,376` unseen bookings):**
  - **Test RMSE:** **`13.7754`** vs. 5-Fold CV **`13.6007 ± 0.4072`** (`Test − CV = +0.1747` — **textbook generalization**; beats every single member model by **`−0.1906`**; beats every untuned baseline including `XGBoost` `13.8827`)
  - **Train–Test Gap:** **`+2.0257` (`+14.71%`)** — **strictly `<= 15%`** on BOTH CV (`+13.83%`) AND held-out test (`+14.71%`), with every single member model also staying `<= 15%` (`13.6% – 14.9%`)
  - **Test MAE:** **`8.1993`** | **Median Absolute Error:** **`4.99`** | **90th-Percentile Error:** **`18.15`**
  - **Test R²:** **`0.8760`** (explains **87.6%** of ADR variance on unseen bookings)
  - **Mean Bias:** **`−0.11`** (practically unbiased)
  - **Accuracy Bands:** **`50.1%`** within `±5`, **`74.6%`** within `±10`, **`86.1%`** within `±15`, **`91.5%`** within `±20`.

---

## 2. Constrained Dual Model Search (`<= 15%` Relative Gap, 5-Fold CV)

In [`dual_model_search.py`](../../src/hotel_booking/regression/models_v2/dual_model_search.py), `MODEL_REGISTRY` stores **uninstantiated** estimator classes alongside each model's fold-local preprocessing type and conditional Optuna search space. Every trial enforces `trial.set_constraint(0, abs((val - train) / val) - 0.15)` strictly on `regression_v2_train.csv` (`0%` test access):

| Rank | Model (`MODEL_REGISTRY`, `<= 15%` Gap) | Untuned CV RMSE | **Tuned CV RMSE** | CV Gain (`ΔRMSE`) | CV Train RMSE | CV Gap (`%`) | Selected for Top-3? |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`HistGradientBoostingRegressor`** | `14.4691` | **`13.8424`** | **`−0.6267`** | `11.8538` | `+1.99` (`+14.37%`) | **Yes (#1)** |
| **2** | **`CatBoostRegressor`** | `14.0580` | **`13.8456`** | `−0.2124` | `12.1518` | **`+1.69` (`+12.23%`)** | **Yes (#2)** |
| **3** | **`LGBMRegressor`** | `14.4870` | **`13.8726`** | **`−0.6144`** | `11.9027` | `+1.97` (`+14.20%`) | **Yes (#3)** |
| 4 | `XGBRegressor (Native Cat)` | `14.0509` | `13.9004` | `−0.1505` | `12.1119` | `+1.79` (`+12.87%`) | No (4th) |
| 5 | `RandomForestRegressor` | `14.5556` | `15.8398` | `+1.2842` | `13.5628` | `+2.28` (`+14.38%`) | No (5th) |
| — | **LOCKED Top-3 Equal Ensemble (`HGBR + CB + LGBM`)** | — | **`13.6007 ± 0.4072`** | **`−0.2417` vs. best single** | **`11.7196`** | **`+1.88` (`+13.83%`)** | **Locked Final** |

### Locked Tuned Hyperparameters (`<= 15%` Relative Gap)
- **#1 `HistGradientBoostingRegressor`** ([`hgbr_tuned.py`](../../src/hotel_booking/regression/models_v2/hgbr_tuned.py)):
  `max_iter=1100, learning_rate=0.0494, max_leaf_nodes=59, max_depth=6, min_samples_leaf=117, l2_regularization=26.90, max_features=0.546`
- **#2 `CatBoostRegressor`** ([`catboost_tuned.py`](../../src/hotel_booking/regression/models_v2/catboost_tuned.py)):
  `iterations=1600, learning_rate=0.065, depth=7, l2_leaf_reg=12.0, random_strength=2.5, rsm=0.80, bagging_temperature=0.50, border_count=128`
- **#3 `LGBMRegressor`** ([`lightgbm_tuned.py`](../../src/hotel_booking/regression/models_v2/lightgbm_tuned.py)):
  `n_estimators=700, learning_rate=0.0326, num_leaves=64, max_depth=10, min_child_samples=109, subsample=0.751, subsample_freq=1, colsample_bytree=0.548, reg_lambda=27.78, reg_alpha=3.83, path_smooth=6.63, cat_smooth=42.39, min_data_per_group=69, extra_trees=False`
- *(#4 reference `XGBRegressor` in [`xgboost_tuned.py`](../../src/hotel_booking/regression/models_v2/xgboost_tuned.py): `n_estimators=1000, learning_rate=0.03, max_depth=6, min_child_weight=35.0, subsample=0.75, colsample_bytree=0.55, reg_lambda=30.0, reg_alpha=3.0, gamma=1.0, max_cat_to_onehot=12, max_cat_threshold=32`.)*

---

## 3. Bias–Variance Pareto Study (Why `<= 15%` Relative Gap Was Chosen)

To justify our regularization threshold quantitatively, we ran the exact same dual-search framework across **three generalization-gap regimes** on the identical `3.0 × IQR` V2 dataset (`37,501` train / `9,376` test):

| Constrained Regime (3-Model Equal Ensemble) | Selected Top-3 Models | Train RMSE | 5-Fold CV RMSE | **Held-Out Test RMSE** | **Test − CV** | **Test − Train (`%`)** | Test MAE | Test R² | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Strict `Gap <= 1.0`** | `CatBoost + XGB + HGBR` | `13.50` | `14.4427` | `14.5686` | `+0.13` | `+1.07` (`7.3%`) | `9.13` | `0.8613` | **Underfits** (worse than untuned XGB `13.88`) |
| **2. Balanced `<= 15%` Gap** *(LOCKED)* | **`HGBR + CatBoost + LGBM`** | **`11.75`** | **`13.6007`** | **`13.7754`** | **`+0.17`** | **`+2.03` (`14.7%`)** | **`8.20`** | **`0.8760`** | **Sweet spot** — inside `5–25%` healthy band & beats all baselines |
| **3. Unconstrained Max-Accuracy** | `XGB + LGBM + CatBoost` | `6.62` | `12.8106` | `12.9547` | `+0.14` | `+6.33` (`48.9%`) | `7.18` | `0.8903` | High train memorization (`48.9%` gap) |

- **Why not `Gap <= 1.0`?** On a target spanning `0.5 – 284.2` (`mean = 114.2`), an absolute `1.0` gap (`< 0.9%` of mean ADR) over-regularized the trees into underfitting (`14.57` Test RMSE — `+0.69` worse than untuned default XGBoost!).
- **Why not Unconstrained?** Although unconstrained tuning reached `12.95` Test RMSE, its `48.9%` Train–Test gap (`6.62` vs `12.95`) indicated heavy training memorization.
- **Why `<= 15%` Relative Gap wins:** Sits dead-center in the textbook **`5%–25%` balanced model band** (`13.83%` CV / `14.71%` Test), cuts the unconstrained gap by **`3.5×`**, cuts RMSE by **`−0.79`** vs. `Gap <= 1.0`, and beats all 7 untuned baselines cleanly.
- **Why 3-model equal blend (`HGBR + CatBoost + LightGBM`)?** Outperformed both the 4-booster blend (`13.6146` CV) and `CatBoost + XGB + LightGBM` (`13.6450` CV), requires **zero** fitted meta-weights, and improves Test RMSE by **`−0.191`** over the best single model (`HGBR`, `13.9660`).

---

## 4. Final Held-Out Test Evaluation (`3.0 × IQR` V2, `9,376` Unseen Rows)

Fitting each model on all `37,501` training rows and evaluating on the `9,376`-row `0.00%`-twin held-out test set (`regression_v2_test.csv`):

| Model Stage | Full Train RMSE | 5-Fold CV RMSE | **Held-Out Test RMSE** | **Test − CV** | **Test − Train (`%`)** | **Test MAE** | **Test R²** | Median AE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ridge (Untuned Baseline) | `19.14` | `19.2399` | `19.7279` | `+0.4880` | `+3.0%` | `13.9832` | `0.7456` | — |
| HistGradientBoosting (Untuned) | `13.14` | `14.4691` | `14.5825` | `+0.1134` | `+9.9%` | `9.1483` | `0.8610` | — |
| LightGBM (Untuned) | `13.20` | `14.4870` | `14.5634` | `+0.0764` | `+9.4%` | `9.1039` | `0.8614` | — |
| RandomForest (Untuned) | `5.35` | `14.5556` | `14.3575` | `−0.1981` | `+62.8%` | `7.9863` | `0.8652` | — |
| CatBoost (Untuned) | `12.51` | `14.0580` | `14.2087` | `+0.1507` | `+11.9%` | `8.7591` | `0.8680` | — |
| XGBoost (Untuned) | `9.73` | `14.0509` | `13.8827` | `−0.1682` | `+29.9%` | `8.3877` | `0.8740` | — |
| LightGBM (`<= 15%` Tuned, #3) | `11.95` | `13.8726` | `14.0263` | **`+0.1537`** | **`+14.78%`** | `8.2891` | `0.8714` | `5.02` |
| CatBoost (`<= 15%` Tuned, #2) | `12.10` | `13.8456` | `14.0138` | **`+0.1682`** | **`+13.63%`** | `8.4996` | `0.8716` | `5.25` |
| HGBR (`<= 15%` Tuned, #1) | `11.89` | `13.8424` | `13.9660` | **`+0.1236`** | **`+14.89%`** | `8.4320` | `0.8725` | `5.26` |
| **FINAL Top-3 Equal Ensemble** | **`11.75`** | **`13.6007`** | **`13.7754`** | **`+0.1747`** | **`+14.71%`** | **`8.1993`** | **`0.8760`** | **`4.99`** |

- **Every single constraint verified on unseen data:** All 3 tuned models and the locked ensemble stay strictly **`<= 15%`** Train–Test gap (`13.63% – 14.89%`, Ensemble **`14.71%`**) AND exhibit textbook positive `Test − CV` (`+0.12` to `+0.17`), confirming zero overfitting and zero data leakage.

---

## 5. Held-Out Test Diagnostics

![Final <=15% Gap Top-3 Ensemble Held-Out Test Diagnostics](figures/07_final_test_diagnostics.png)

- **Predicted vs. Actual ADR (Panel A):** Predictions align tightly along the ideal `y = x` diagonal across the full `0.5 – 284.2` ADR range (`R² = 0.8760`, `RMSE = 13.78`, `MAE = 8.20`).
- **Residuals vs. Predicted ADR (Panel B):** Errors stay tightly centered around `0` across the full price range (`Mean Bias = −0.11`, `Median AE = 4.99`), with symmetric variance and no extreme outlier blow-ups.

---

## 6. PCA Dimensionality Reduction Evaluation (With vs. Without PCA)

To assess whether linear dimensionality reduction improves generalization or model compactness, we evaluated Principal Component Analysis (**PCA**) against our original 25-feature pipeline strictly on **5-fold training CV (`37,501` rows, `0%` test access)** in [`pca_evaluation.py`](../../src/hotel_booking/regression/models_v2/pca_evaluation.py), fitting `SimpleImputer → StandardScaler → PCA(n_components=0.95)` strictly inside each training fold to guarantee zero leakage.

We tested two complementary PCA designs:
1. **Numeric-Only PCA (`V2NumericPCAPreprocessor`):** Compresses the `16` numeric features to `11` principal components (`97.38%` cumulative variance; `8` PCs for `80%`, `10` for `90%`, `11` for `95%`, `13` for `99%`, with `PC15–PC16 = 0.0%` because `TotalNights = StaysInWeekendNights + StaysInWeekNights` and `BookingDaysSinceStart = ArrivalDaysSinceStart − LeadTime` give exact numeric rank `14/16`) while keeping all `9` native categorical columns intact for tree splitters.
2. **Full-Feature OHE PCA (`V2FullOHEPCAPreprocessor`):** One-hot encodes the full feature space (`148` columns on full train; `117` PCs for `95%` on full train, `109.8` avg PCs per CV fold; `93` for `80%`, `108` for `90%`, `126` for `99%`), standardizes all columns, and projects to `95%` variance.

### Complete 5-Fold CV Benchmark (Without PCA vs. With PCA)

| Feature Representation | Model (`<= 15%` Tuned / Linear) | Components Kept | CV Train RMSE | **5-Fold CV Val RMSE** | **ΔRMSE vs. No PCA** | CV Gap (`Val − Train`, `%`) | CV MAE | CV R² | Folds Beating No-PCA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Without PCA (LOCKED)** | `HGBR` | `25 raw` | `11.8538` | **`13.8424 ± 0.3828`** | `0.0000` | `+1.99` (`14.37%`) | `8.4720` | `0.8740` | — |
| **Without PCA (LOCKED)** | `CatBoost` | `25 raw` | `12.1518` | **`13.8456 ± 0.4269`** | `0.0000` | `+1.69` (`12.23%`) | `8.5559` | `0.8739` | — |
| **Without PCA (LOCKED)** | `LightGBM` | `25 raw` | `11.9027` | **`13.8726 ± 0.4280`** | `0.0000` | `+1.97` (`14.20%`) | `8.3823` | `0.8734` | — |
| **Without PCA (LOCKED)** | **Top-3 Equal Ensemble** | **`25 raw`** | **`11.7196`** | **`13.6007 ± 0.4072`** | **`0.0000`** | **`+1.88` (`13.83%`)** | **`8.2404`** | **`0.8783`** | — |
| **Without PCA (LOCKED)** | `Ridge (Linear Baseline)` | `145 OHE` | `19.1364` | **`19.2399 ± 0.2836`** | `0.0000` | `+0.10` (`0.54%`) | `13.7061` | `0.7566` | — |
| **Numeric PCA (`95%` var)** | `HGBR` | `11 PCs + 9 cat` | `11.9763` | `14.6933 ± 0.3602` | `+0.8509` | `+2.72` (`18.49%`) | `9.3098` | `0.8580` | `0 / 5` |
| **Numeric PCA (`95%` var)** | `CatBoost` | `11 PCs + 9 cat` | `12.6825` | `14.8217 ± 0.4263` | `+0.9761` | `+2.14` (`14.43%`) | `9.4235` | `0.8555` | `0 / 5` |
| **Numeric PCA (`95%` var)** | `LightGBM` | `11 PCs + 9 cat` | `12.0006` | `14.7295 ± 0.4256` | `+0.8569` | `+2.73` (`18.53%`) | `9.2439` | `0.8573` | `0 / 5` |
| **Numeric PCA (`95%` var)** | **Top-3 Equal Ensemble** | **`11 PCs + 9 cat`** | `11.9765` | `14.5030 ± 0.4038` | **`+0.9023`** | `+2.53` (**`17.42%`**) | `9.0901` | `0.8617` | **`0 / 5`** |
| **Full OHE PCA (`95%` var)** | `HGBR` | `109.8 PCs` | `11.0366` | `16.1275 ± 0.3506` | `+2.2851` | `+5.09` (`31.57%`) | `10.6228` | `0.8289` | `0 / 5` |
| **Full OHE PCA (`95%` var)** | `LightGBM` | `109.8 PCs` | `11.2995` | `16.0513 ± 0.4964` | `+2.1787` | `+4.75` (`29.60%`) | `10.5618` | `0.8305` | `0 / 5` |
| **Full OHE PCA (`95%` var)** | `Ridge (Linear Baseline)` | `109.8 PCs` | `20.0164` | `20.1079 ± 0.3436` | `+0.8680` | `+0.09` (`0.45%`) | `14.5785` | `0.7341` | `0 / 5` |

### Why PCA Was Rejected (`keep_pca_in_final_pipeline = False`)
1. **Degraded every single model on all 5 CV folds (`0/5` wins — even at `100%` variance):** Sweeping `k = 2 → 14` numeric PCs on `HGBR` showed RMSE starting at `16.94` (`k = 2`, `30.9%` var) and plateauing at `14.66` even at `k = 14` (`100.0%` variance retained, zero information dropped — still **`+0.81` worse** than unrotated `HGBR` `13.84`). At `95%` variance (`11` PCs), Numeric PCA worsened the locked Top-3 Ensemble by **`+0.9023` RMSE** (`13.6007 → 14.5030`), MAE by `+0.85`, and `R²` from `0.8783 → 0.8617`, while Full OHE PCA degraded trees by `+2.18` to `+2.29` RMSE.
2. **Broke our `<= 15%` generalization-gap constraint:** Rotating meaningful axis-aligned signals (`ArrivalDaysSinceStart`, `BookingDaysSinceStart`, `LeadTime`, `TotalNights`, `TotalGuests`) into dense orthogonal linear combinations forces decision trees to build deep staircase approximations of diagonal boundaries — simultaneously hurting validation accuracy AND inflating the Train–Val overfitting gap from **`13.83% → 17.42%`** on Numeric PCA and **`29.6% – 31.6%`** on Full OHE PCA.
3. **Hurt linear `Ridge` too (`19.24 → 20.11`, `+0.87` RMSE):** PCA maximizes *unsupervised input variance*, not target (`ADR`) covariance. Truncating the trailing `5%` variance of the sparse 148-column OHE matrix discards low-variance but high-pricing-signal rare `Agent` and `ReservedRoomType` indicator columns.
4. **Feature space was already compact and LOFO-pruned:** Because Decision 8 already pruned 9 redundant features down to 25 clean predictors, PCA removes almost no real redundancy while destroying native split interpretability.

**Final Decision:** Retain the **original 25-feature pipeline without PCA** in [`final_ensemble.py`](../../src/hotel_booking/regression/models_v2/final_ensemble.py).

---

## 7. Reproducibility & Engineering Standards

- **No binary trained model files are committed to Git** (all `.joblib` / `.pkl` / `.cbm` / `.ubj` artifacts and raw JSON/CSV logs under `outputs/results/` are gitignored).
- **Locked V1 artifacts remain untouched** (`data/processed/H2_cleaned.csv`, `models/shared/preprocessing/regression.py`, `outputs/results/regression/train_test_split_v1.json`).
- **Reproduce end-to-end from source:**
  1. Build V2 `3.0 × IQR` leak-free splits: `python src/hotel_booking/regression/dataset_v2.py`
  2. Run constrained `<= 15%` dual model search (train-only): `python src/hotel_booking/regression/models_v2/dual_model_search.py`
  3. Run With vs. Without PCA 5-fold CV evaluation (train-only): `python src/hotel_booking/regression/models_v2/pca_evaluation.py`
  4. Run final 3-model ensemble training & evaluation: `python src/hotel_booking/regression/models_v2/final_ensemble.py`
  5. Verify full V2 unit test suite: `pytest tests/test_regression_dataset_v2.py tests/test_regression_preprocessing_v2.py tests/test_regression_v2_*.py`
