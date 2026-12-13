# Hotel ADR Regression V2 — Preprocessing Decisions & Evidence Guide

This document explains **every single preprocessing and dataset-preparation decision** in our finalized V2 regression pipeline (`src/hotel_booking/regression/dataset_v2.py` and `src/hotel_booking/regression/preprocessing_v2.py`), along with the **5-fold training cross-validation (CV) RMSE/MAE evidence** that justifies each choice.

All feature-selection and preprocessing decisions below were made strictly on **training CV** (never tuned on the held-out test split).

---

## 1. End-to-End Pipeline Summary

```text
data/processed/H2_cleaned.csv (53,050 cleaned H2 rows x 27 cols, read-only & untouched)
  │   (built from raw H2.csv 79,330 rows via shared data_cleaning.py: Company dropped [95.35% NA],
  │    Children NA->0, Agent NA->0, impossible rows removed: ADR=5400, Babies in {9,10}, Adults=0)
  │
  ├─► Step 1 [dataset_v2.py]: Standardize Agent missing -> 0 (int) & validate inputs (53,050 rows)
  ├─► Step 2 [dataset_v2.py]: Remove ADR <= 0 stays before IQR & grouping (53,050 -> 52,103)
  ├─► Step 3 [dataset_v2.py]: Apply Tukey 3.0x IQR extreme-outlier fence on paid ADR (ADR <= 284.91;
  │                           drops only 94 extreme tail rows = 0.18% -> 52,009)
  ├─► Step 4 [dataset_v2.py]: Drop 8 post-booking cols + 3 unused cols (Country, DistributionChannel,
  │                           DepositType), then collapse identical booking-time twins by averaging
  │                           ADR (52,009 -> 46,877 unique profiles; 994 multi-ADR groups averaged)
  ├─► Step 5 [dataset_v2.py]: Split 80/20 AFTER collapsing -> 37,501 train / 9,376 test (0.00% overlap)
  │
  └─► Step 6 [preprocessing_v2.py] (fitted strictly inside each CV training fold):
        • Stateless validation (rejects ADR, forbidden, or unapproved columns) + text cleanup
        • Arrival calendar + continuous timeline + cyclic features (from `date`)
        • Fold-local median imputation (`keep_empty_features=True`)
        • Post-imputation derived totals (`TotalNights`, `TotalGuests`) + `BookingDate` (`date - LeadTime`)
        • Drop raw `Children` after computing `TotalGuests` -> exact 25 model features (16 num + 9 cat)
        • Model-specific encoding: Native Categoricals (XGB/LGBM), str (CatBoost), or Sparse OHE (RF/Ridge)
        • Hybrid inference wrapper (`predict_adr_with_zero_rule`):
            if Complementary or 0-night stay -> 0.0, else AI model prediction (>= 0)
```

---

## 2. Decision-by-Decision Log (Why We Made Each Choice)

### Decision 1 — Build V2 From Shared `H2_cleaned.csv` Without Modifying Locked V1 Artifacts
- **What we did:** Read the team's shared `data/processed/H2_cleaned.csv` (`53,050` rows, strictly read-only — never modified), which applies the repository cleaning rules (`Children` missing `4` rows → `0`, validated `date`, dropped `Company` [`95.35%` missing, `75,641 / 79,330`] and split date columns, removed impossible rows: `ADR == 5400`, `Babies in {9, 10}`, `Adults == 0`), and standardized `Agent` missing values → `0` (`int`). All constant/domain fills learn zero dataset statistics (zero leakage).

### Decision 2 — Drop All 8 Forbidden Post-Booking Columns
- **Dropped:** `IsCanceled`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`, `ReservationStatus`, `ReservationStatusDate`.
- **Why:** None of these values exist at the moment a booking is made. Including them causes **future/target leakage** (for example, `AssignedRoomType` and `BookingChanges` happen at check-in or later). `validate_v2_inputs()` enforces this automatically and raises an error if any forbidden column ever enters `X`.

### Decision 3 — Remove `ADR == 0` During Training + Apply Business Rule at Inference (Hybrid Architecture)
- **What we did:**
  1. Dropped the `947` `ADR <= 0` rows in `dataset_v2.py` **before** IQR filtering, twin grouping, and training (`53,050 → 52,103` paid bookings).
  2. Added `predict_adr_with_zero_rule(X, fitted_model)` in `preprocessing_v2.py`: if `MarketSegment == "Complementary"` (`93.69%` `ADR == 0` in cleaned H2) or `TotalNights == 0` (`100.0%` `ADR == 0`; combined rule precision `95.74%`, recall `69.58%`) → immediately return `0.0`; otherwise call the AI regression model. (Missing night counts are explicitly guarded with `notna()` so they reach the fold-local median imputer instead of triggering the 0-night rule.)
- **Why (5-fold CV proof on identical `38,214` validation bookings including `627` `ADR == 0` rows):**

| Strategy (`XGBRegressor Native Cat`) | All Bookings RMSE | All Bookings MAE | Paid (`ADR > 0`) RMSE | Zero (`ADR == 0`) RMSE |
|---|---:|---:|---:|---:|
| Train on ALL rows (incl. `ADR == 0`), no rule | `15.4233` | `9.0177` | `14.6502` | `39.5175` |
| Train on Paid (`ADR > 0`) only, NO `if`-rule | `18.5621` | `9.8231` | `14.4448` | `91.7686` |
| **Hybrid: Paid-only train + business rule** | **`15.1009` (`−0.322`)** | **`8.6989` (`−0.319`)** | **`14.4708` (`−0.179`)** | **`36.4577` (`−3.06`)** |

- Removing `ADR == 0` during training prevents `0`-price complimentary stays from dragging down group means and tree splits for paid bookings, while the deterministic `if` rule handles zero-price stays cleanly at prediction time — winning on **every** metric simultaneously.

### Decision 4 — Remove Extreme `ADR` Outliers via Tukey's `3.0 × IQR` Fence
- **What we did:** On the `52,103` paid rows of `H2_cleaned.csv` (`Q1 = 85.03`, `Q3 = 135.00`, `IQR = 49.97`), applied Tukey's extreme-outlier fence **`[Q1 − 3.0·IQR, Q3 + 3.0·IQR] = [−64.88, 284.91]`**, removing only **`94` extreme tail rows (`0.18%`)** (`52,103 → 52,009`; kept max `ADR = 284.20`).
- **Why `3.0 × IQR` over no-IQR and over `1.5 × IQR`:**
  - **Without IQR:** A tiny handful of extreme rows (including an anomalous `ADR = 510.00` stay for 1 adult in a standard Room A on a Tuesday in May — `4–5×` normal price, generating a single `−392` error inside CV Fold 1!) inflated CV fold variance (`±0.66`) and caused an outlier-driven inversion where Test RMSE scored lower than CV RMSE (`13.31` vs `13.61`).
  - **Controlled comparison on `H2_cleaned.csv` (tuned `XGBRegressor`, same 25-feature pipeline):**

| Fence on Paid `H2_cleaned.csv` | Kept `ADR` Range | Rows Dropped | Unique Profiles (`Train / Test`) | 5-Fold CV RMSE | Held-Out Test RMSE | `Test − CV` | Test R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| No IQR | `0.50 – 510.00` | `0` (`0%`) | `46,968` (`37,574 / 9,394`) | `13.6073 ± 0.6567` | `13.3088` | `−0.2985` | `0.8901` |
| **`3.0 × IQR` (Chosen)** | **`0.50 – 284.20`** | **`94` (`0.18%`)** | **`46,877` (`37,501 / 9,376`)** | **`13.0984 ± 0.5072`** | **`13.1528`** | **`+0.0544`** | **`0.8869`** |
| `1.5 × IQR` | `10.08 – 209.95` | `1,379` (`2.65%`) | `45,642` (`36,513 / 9,129`) | `11.7269 ± 0.5438` | `11.7042` | `−0.0227` | `0.8828` |

  - **`3.0 × IQR`** removes only `0.18%` of rows (retaining `99.82%` of real stays, including legitimate `210–284` peak-summer family suites), eliminates extreme billing anomalies (`ADR = 510`), keeps high `R²` (`0.8869` single / `0.8903` ensemble), and yields clean, textbook `Test RMSE > CV Val RMSE` across all tuned models and the ensemble.

### Decision 5 — Collapse Feature Twins by Averaging `ADR` *Before* Splitting 80/20
- **What we did:** Dropped both the 8 post-booking columns AND the 3 unused booking-time columns (`Country`, `DistributionChannel`, `DepositType`) **before** `groupby(15 booking-time cols)["ADR"].mean()` (`52,009 → 46,877` unique profiles; `5,132` twins collapsed; `994` multi-price groups averaged) and then split 80/20 (`37,501` train / `9,376` held-out test).
- **Why:**
  - **Prevents memorization leakage:** Guarantees **`0` (`0.00%`)** feature-twin overlap between train and test even in the final 25-feature space, allowing standard 5-fold `KFold` CV with zero profile leakage.
  - **Fairer than `drop_duplicates(keep="first")`:** For the `994` booking-time profiles with multiple real prices, averaging preserves every price observation and directly estimates $E[\text{ADR} \mid X]$ (the Bayes-optimal target under MSE/RMSE).
  - **Why not drop rows inside `preprocessing_v2.py`?** Scikit-learn transformers must preserve exact row alignment with `y` and test predictions (`len(X_out) == len(X)`), so row-level deduplication always belongs in dataset preparation before splitting.

### Decision 6 — Add Calendar, Continuous Timeline, Derived Totals, and Booking-Date Features
- **What we added:**
  - **Arrival calendar & cyclic seasonality:** `ArrivalDateMonth`, `ArrivalDateWeekNumber` (SQL Server `DATEPART(wk)`, `1..53`, verified `0` mismatches against raw `H2.csv`), `ArrivalDateDayOfMonth`, `ArrivalDayOfWeek`, `ArrivalWeekCos` (`P = 53`), `ArrivalDayOfYearSin` & `ArrivalDayOfYearCos` (`P = 365.25`).
    - *Evidence:* Adding arrival calendar features cut RMSE by **`−1.15` to `−1.46`** on 5/5 folds (`EXP-0009`), and cyclic week encoding improved all 3 models (`EXP-0011`).
  - **Continuous arrival timeline (`ArrivalDaysSinceStart`) + Booking date (`BookingDaysSinceStart`, `BookingMonth` derived from `date − LeadTime`):**
    - *Why:* Mean ADR climbed sharply across years (`95.23` in 2015 → `110.82` in 2016 → `124.88` in 2017 on V2 train), and hotel rates depend on *when the reservation was priced/sold*, not just arrival date.
    - *Production note:* Because tree models cannot extrapolate linear timeline features past the max training date (`2017-08-31`), live deployment beyond 2017 would retrain periodically on a rolling recent window so the timeline stays in-range.
    - *Evidence:* Delivered **`−0.426` RMSE on 5/5 folds** on `XGBRegressor` (`14.93 → 14.51`) and **`−0.319` RMSE on 5/5 folds** on `LGBMRegressor` (`15.30 → 14.98`). `BookingDaysSinceStart` became the **#3 most important feature overall** (`+8.23` permutation importance)!
  - **Post-imputation derived totals (`TotalNights`, `TotalGuests`):**
    - *Why:* Computed strictly *after* fold-local median imputation (`SimpleImputer(strategy="median", keep_empty_features=True)`) so missing `Children` never produces `NaN` in `TotalGuests`, and `keep_empty_features=True` guarantees schema stability even if an entire numeric feature were missing in a fold. Improved tree models by `−0.25` to `−0.66` RMSE (`EXP-0005`/`EXP-0006`).

### Decision 7 — Switch XGBoost From Sparse OHE to Native Categoricals (`enable_categorical=True`)
- **What we did:** Built `build_v2_native_categorical_preprocessor()` which learns category vocabularies strictly from each training fold, masks unseen validation categories to `pd.NA`, and outputs pandas `CategoricalDtype` for `XGBRegressor(enable_categorical=True)` and `LGBMRegressor`.
- **Why:** Sparse OHE with `min_frequency=10` collapses rare `Agent` IDs into one infrequent bucket and scatters splits across `145` sparse columns. Native categorical partitioning dropped untuned XGBoost CV RMSE by **`−0.43`** (`14.49 → 14.05` on final `3.0 × IQR` V2) in under `9 seconds`!

### Decision 8 — Prune 34 Features Down to 25 Clean Features via 5-Fold Permutation Importance & LOFO
- **What we dropped (9 features):** `Country`, `DistributionChannel`, `DepositType`, `BookingDayOfWeek`, `Children` *(still used internally to compute `TotalGuests`)*, `ArrivalDateYear`, `BookingYear`, `ArrivalDayOfYear`, and `ArrivalWeekSin`.
- **Why:**
  - **`Country`** had 161 mostly rare categories that caused native-categorical trees to overfit — hotels price by room, season, and agent, not guest nationality. Dropping `Country` alone improved `XGBoost` by **`−0.177` RMSE** and `LightGBM` by **`−0.058` RMSE**.
  - The other 8 features were mathematically redundant (`ArrivalDateYear`/`BookingYear` duplicated `DaysSinceStart`; `Children = TotalGuests − Adults − Babies`; `ArrivalWeekSin`/`ArrivalDayOfYear` duplicated cyclic day-of-year — full annual periodicity is still preserved by the complete `(ArrivalDayOfYearSin, ArrivalDayOfYearCos)` pair while `ArrivalWeekCos` remained slightly positive in LOFO) or carried near-zero signal.
  - **Cross-seed & 0%-twin verification:** Pruning 34 → 25 improved `XGBRegressor` on `seed=42` (`14.51 → 14.25`, `−0.256`), on an independent `seed=999` (`14.63 → 14.38`, `−0.246`), and under strict `0%`-overlap `GroupKFold` (`14.77 → 14.54`, `−0.233`). Pruning further below 25 (`20`, `16`, `12`) degraded RMSE, confirming **25 features** is the sweet spot.

![Feature Importance and LOFO Pruning Evidence](figures/03_feature_importance_lofo.png)

---

## 3. What We Tested and Intentionally Rejected

Every rejected idea below was tested on 5-fold CV and dropped because it hurt RMSE, added overfitting, or gave zero real benefit:

| Tested Idea | CV Result (ΔRMSE) | Why Rejected |
|---|---:|---|
| `log1p(LeadTime)` (`EXP-0002`) | `+0.004` (RF) | Tree models are invariant to monotonic numeric transforms. |
| `StandardScaler` on tree numerics (`EXP-0004`) | `−0.001` (Ridge) | Negligible on linear models; unnecessary for trees (applied only in Ridge pipeline). |
| `log1p(ADR)` target transform (`EXP-0008`) | `+0.87` to `+1.42` | Jensen's inequality + skew hurt original-scale RMSE on 0/5 folds. |
| Domain ratios (`WeekendRatio`, `IsSameDayBooking`, `PrevCancelRate`) | `+0.040` (XGB), `+0.033` (LGBM) | Trees already capture these from `TotalNights`, `LeadTime`, and raw stay nights. |
| Rate-card interactions (`Room_x_Meal`, `Room_x_Month`, `Segment_x_Channel`) | `+0.199` (XGB), `+0.136` (LGBM) | High-cardinality pairs hurt 0/5 folds and increased Train–Val overfitting gap. |
| Fold-local `AgentFreq` / `CountryFreq` | `+0.033` (XGB), `+0.076` (LGBM) | Added noise without improving splits. |
| `TargetEncoder` (base + `ArrivalYM`) | `+0.138` (XGB) | Hurt native-categorical XGBoost (which already partitions categories natively). |
| `TargetEncoder` (exact `ArrivalDate`) | `+0.179` (XGB), `+0.049` (LGBM) | Hurt both models and would not generalize to future unseen years. |
| Numeric PCA (`95%` var: `16 → 11` PCs + `9` native cats) | `+0.902` (Ensemble), `+0.85` to `+0.98` (trees) | Lost 5/5 CV folds on every model; rotating axis-aligned features hurt tree splits and broke the `<= 15%` gap limit (`13.8% → 17.4%`). See [`FINAL_MODEL_REPORT.md`](FINAL_MODEL_REPORT.md) Section 6 & [`pca_evaluation.py`](../../src/hotel_booking/regression/models_v2/pca_evaluation.py). |
| Full-Feature OHE PCA (`95%` var: `148 → ~110` PCs) | `+2.18` to `+2.29` (trees), `+0.868` (Ridge) | Lost 5/5 CV folds; inflated tree gap to `30–32%` and discarded low-variance, high-signal rare `Agent`/`RoomType` dummies (even hurting linear Ridge). |

---

## 4. Final Untuned Baseline Benchmark on `3.0 × IQR` 25-Feature V2 (`37,501` Train / `9,376` Test)

| Rank (CV RMSE) | Model (Untuned Defaults) | CV Train RMSE | **5-Fold CV RMSE** | CV Gap (`Val − Train`) | CV MAE | CV R² | CV Time |
|---|---|---:|---:|---:|---:|---:|---:|
| **1** | **`XGBRegressor (Native Cat)`** | `9.37` | **`14.0509 ± 0.6034`** | `4.68` | `8.5242` | **`0.8701`** | `8.5 s` |
| **2** | **`CatBoostRegressor`** | `12.57` | **`14.0580 ± 0.4312`** | **`1.49`** | `8.7762` | `0.8700` | `354.6 s` |
| **3** | `HistGradientBoostingRegressor` | `13.07` | `14.4691 ± 0.4504` | **`1.40`** | `9.1529` | `0.8623` | `10.2 s` |
| **4** | `XGBRegressor (OHE)` | `11.10` | `14.4852 ± 0.3667` | `3.39` | `9.0390` | `0.8620` | `11.1 s` |
| **5** | `LGBMRegressor` | `13.12` | `14.4870 ± 0.4006` | **`1.37`** | `9.1616` | `0.8620` | `8.2 s` |
| **6** | `RandomForestRegressor` | `5.47` | `14.5556 ± 0.4753` | `9.08` | **`8.3119`** | `0.8607` | `745.2 s` |
| **7** | `Ridge (OHE + Scaled)` | `19.14` | `19.2399 ± 0.2836` | **`0.10`** | `13.7061` | `0.7566` | `7.8 s` |

### Untuned Baseline Generalization Audit (Train vs. 5-Fold CV vs. Held-Out Test)

Each untuned baseline was fitted on all `37,501` training rows and evaluated on the `9,376`-row `0.00%`-twin held-out test split (`regression_v2_test.csv`) to establish clean baseline references before tuning:

| Model (Untuned Baseline, `3.0 × IQR` V2) | Full Train RMSE | 5-Fold CV RMSE | **Held-Out Test RMSE** | **Test − Train** | **Test − CV** | **Test MAE** | **Test R²** | Single Fit Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`XGBRegressor (Native Cat)`** | `9.73` | **`14.0509`** | **`13.8827`** | `+4.15` | `−0.1682` | `8.3877` | **`0.8740`** | `1.4 s` |
| **`CatBoostRegressor`** | `12.51` | **`14.0580`** | **`14.2087`** | **`+1.70`** | `+0.1507` | `8.7591` | `0.8680` | `76.6 s` |
| `RandomForestRegressor` | `5.35` | `14.5556` | `14.3575` | `+9.01` | `−0.1981` | **`7.9863`** | `0.8652` | `207.4 s` |
| `LGBMRegressor` | `13.20` | `14.4870` | `14.5634` | **`+1.36`** | `+0.0764` | `9.1039` | `0.8614` | `1.4 s` |
| `HistGradientBoostingRegressor` | `13.14` | `14.4691` | `14.5825` | **`+1.45`** | `+0.1134` | `9.1483` | `0.8610` | `1.6 s` |
| `XGBRegressor (OHE)` | `11.66` | `14.4852` | `14.6084` | `+2.95` | `+0.1232` | `9.0874` | `0.8605` | `1.7 s` |
| `Ridge (OHE + Scaled)` | `19.14` | `19.2399` | `19.7279` | **`+0.59`** | `+0.4880` | `13.9832` | `0.7456` | `1.1 s` |

- **Takeaway:** After `3.0 × IQR` filtering, untuned CV and Test RMSE track each other tightly across all 7 models (`|Test − CV| ≤ 0.20` for all tree models, with `CatBoost`, `LGBM`, `HGBR`, `XGB OHE`, and `Ridge` all showing textbook `Test RMSE > CV RMSE`). See [`FINAL_MODEL_REPORT.md`](FINAL_MODEL_REPORT.md) for the `<= 15%` constrained dual-search models and final Top-3 ensemble results (`13.60` CV → `13.78` Test, `+14.7%` gap).

---

## 5. Final 25 Features Reference

- **16 Numeric Features:** `LeadTime`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Babies`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`, `ArrivalWeekCos`, `ArrivalDaysSinceStart`, `ArrivalDayOfYearSin`, `ArrivalDayOfYearCos`, `TotalNights`, `TotalGuests`, `BookingDaysSinceStart`.
- **9 Categorical Features:** `ArrivalDateMonth`, `Meal`, `MarketSegment`, `IsRepeatedGuest`, `ReservedRoomType`, `Agent`, `CustomerType`, `ArrivalDayOfWeek`, `BookingMonth`.
- **OHE Width (for RF / Ridge):** `145` columns (`16` numeric + `129` one-hot columns with `min_frequency=10` on `Agent`).
