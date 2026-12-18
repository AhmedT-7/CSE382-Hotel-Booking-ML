# Hotel Booking Regression

## Objective

Predict the average daily rate (ADR) of a hotel booking from its booking attributes, using the H2 hotel booking dataset. Five model families are compared: linear regression, decision tree, random forest, XGBoost and LightGBM. Linear regression provides an untuned reference. Four other families have baseline and tuned versions.

## Prediction Point

The model is assumed to predict ADR at the moment a booking is created. This requires confirmation-time inputs. The availability of Country and DepositType is uncertain.

## Data and Split

The dataset is cleaned by the shared cleaning step and split 70/15/15 into train, validation and test using the team split. Rows are grouped by a hash of their contents, so identical bookings always fall in the same partition and a duplicate of a training row can never appear in validation or test.

One booking has an ADR of 5400, while the next highest is about 370. Its cause is unknown, and a single row of that size dominates RMSE and R2. It is dropped from every partition after the split (ADR below 1000 is kept), so the team split is left unchanged.

## Features

Twenty-two features are used: LeadTime, ArrivalDateYear, ArrivalDateMonth, ArrivalDateWeekNumber, ArrivalDateDayOfMonth, StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies, Meal, MarketSegment, DistributionChannel, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled, ReservedRoomType, DepositType, CustomerType, Country, and the two derived columns TotalNights and TotalGuests. The excluded columns and the reasons are listed in the leakage audit below.

## Pipeline

Preprocessing and model are wrapped in a single scikit-learn Pipeline for every model.

| Step | Numeric columns | Categorical columns |
|---|---|---|
| Impute | Median | Constant "Missing" |
| Transform | Standard scaling | One-hot encoding |

Because the preprocessor lives inside the pipeline, it is refit on the training part of every cross-validation fold, so no statistics from held-out rows leak into tuning. Each saved artifact is one pipeline that takes raw rows and predicts ADR directly.

## Models and Search Space

Baselines use library defaults with `random_state=42`, except the random forest, which uses `min_samples_leaf=5` to keep tree size manageable.

| Model | Tuned parameters | Values searched |
|---|---|---|
| Linear Regression | none | not tuned |
| Decision Tree | max_depth | 5, 10, 20, None |
| | min_samples_split | 2, 10, 20 |
| Random Forest | n_estimators, max_depth, min_samples_leaf | [100, 300], [None, 20], [1, 5] |
| XGBoost | n_estimators | 300, 600 |
| | learning_rate | 0.05, 0.1 |
| | max_depth | 6, 10 |
| LightGBM | n_estimators | 300, 600 |
| | learning_rate | 0.05, 0.1 |
| | num_leaves | 31, 63 |

Tuning uses GridSearchCV with 3-fold GroupKFold on the training rows, grouped by the same row hashes as the main split, and scores each combination by negative RMSE.

## Winning settings from the locally fitted pipelines

- Decision tree — max_depth=20, min_samples_split=20
- Random Forest — n_estimators=300, max_depth=None, min_samples_leaf=1
- XGBoost — n_estimators=600, learning_rate=0.1, max_depth=10
- LightGBM — n_estimators=600, learning_rate=0.1, num_leaves=63

## Validation Results

Used for all tuning and model comparison. Sorted by RMSE. Time is the wall-clock seconds for one fit on the baseline rows, and for the complete grid search (including the final refit) on the tuned rows. The tuned random forest time is approximate.

| Model | MAE | RMSE | R2 | Time (s) |
|---|---|---|---|---|
| XGBoost (Tuned) | 10.34 | 16.93 | 0.8095 | 47.87 |
| LightGBM (Tuned) | 10.58 | 16.95 | 0.8092 | 32.91 |
| XGBoost (Baseline) | 11.76 | 18.00 | 0.7847 | 3.54 |
| Random Forest (Tuned) | 10.45 | 18.27 | 0.7782 | about 1,320 |
| LightGBM (Baseline) | 12.19 | 18.47 | 0.7733 | 0.53 |
| Random Forest (Baseline) | 10.96 | 18.60 | 0.7702 | 29.94 |
| Decision Tree (Tuned) | 12.62 | 21.82 | 0.6836 | 32.14 |
| Linear Regression (Baseline) | 16.88 | 23.25 | 0.6409 | 1.48 |
| Decision Tree (Baseline) | 12.62 | 24.00 | 0.6172 | 3.65 |

![Validation RMSE by model](../outputs/regression/regression_rmse.png)

## Test Results

Each saved pipeline scored once on the held-out test partition, after all choices were made on validation.

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| LightGBM (Tuned) | 10.03 | 15.87 | 0.8394 |
| XGBoost (Tuned) | 9.76 | 15.98 | 0.8372 |
| Random Forest (Tuned) | 9.80 | 16.91 | 0.8177 |
| XGBoost (Baseline) | 11.47 | 17.40 | 0.8071 |
| Random Forest (Baseline) | 10.31 | 17.45 | 0.8058 |
| LightGBM (Baseline) | 11.66 | 17.66 | 0.8012 |
| Decision Tree (Tuned) | 11.89 | 20.03 | 0.7441 |
| Decision Tree (Baseline) | 11.97 | 22.33 | 0.6822 |
| Linear Regression (Baseline) | 16.75 | 23.33 | 0.6531 |

## Diminishing Returns

The random forest shows what extra tuning effort buys once a model is already reasonably configured. Its tuned version improves on the baseline by 0.0080 R2 on validation (0.7702 to 0.7782) and by 0.0119 R2 on test (0.8058 to 0.8177), with test RMSE falling from 17.45 to 16.91. The gain points the same way on both partitions, so it is unlikely to be noise, but it is small.

The cost was large. The baseline forest fits in about 30 seconds, while the grid search took about 22 minutes. By comparison, tuning LightGBM added 0.036 validation R2 in about 33 seconds, and tuning XGBoost added 0.025 in about 48 seconds. Beyond a sensible configuration, more compute spent on a forest buys very little, and the tuned forest still finishes behind both boosted models on test (0.8177 against 0.8372 and 0.8394).

## Final Model

Tuned XGBoost has the best validation scores on all three metrics, so it is the selected model. Its test score is MAE 9.76, RMSE 15.98 and R2 0.8372.

## Findings

Gradient boosting is clearly strongest. Tuned XGBoost and LightGBM are separated by less than 0.001 R2 on validation and 0.002 on test, which is within split-to-split noise, so they should be treated as equivalent.

Tuning helps every model that was tuned. For the decision tree it limits overfitting, and for XGBoost and LightGBM it improves validation R2 by about 0.025 and 0.036. For the random forest the improvement is only 0.008.

Tuning is also where the time goes. Tuned XGBoost takes about 13 times longer than its baseline and tuned LightGBM over 60 times longer, while LightGBM remains the fastest model to fit once its parameters are fixed. The random forest search is the most expensive by a wide margin for the smallest return.

Linear regression sets the floor at an R2 of about 0.65, so most of the signal is non-linear. Test scores are higher than validation scores for every model, while the ranking of the boosted models and the forest relative to one another is the same on both. The two partitions have nearly the same ADR spread, so the gap reflects which bookings fall in each slice rather than a problem in the pipeline.

## Leakage Audit

### Risks in the ADR task

Direct leakage would be any column that contains or is computed from ADR. Indirect leakage is any column whose value is only settled after the booking is made, because the model would then use information that does not exist at the prediction point. A third risk is duplicate or near-duplicate rows landing on both sides of a split, and a fourth is preprocessing statistics computed on rows the model is later evaluated on.

### Excluded columns

| Column | Reason for exclusion |
|---|---|
| ADR | The target |
| IsCanceled | Final outcome, unknown at booking time |
| ReservationStatus | Final outcome, unknown at booking time |
| ReservationStatusDate | Date of the final status change, unknown at booking time |
| AssignedRoomType | Room assigned at or near check-in, after the booking is made |
| BookingChanges | Accumulates amendments after the booking is created |
| DaysInWaitingList | Known only once the booking is confirmed |
| RequiredCarParkingSpaces | Requested after booking, closely tied to the stay |
| TotalOfSpecialRequests | Accumulates over time after booking |
| Agent | High-cardinality identifier with many missing values |
| Company | High-cardinality identifier with many missing values |

### Why the kept features are valid at the prediction point

Arrival date fields, stay length, guest counts, meal plan, market segment, distribution channel, customer type, room type reserved and lead time are assumed to be chosen by the guest or recorded by the property when the booking is created. PreviousCancellations, PreviousBookingsNotCanceled and IsRepeatedGuest describe the guest's history before this booking. TotalNights and TotalGuests are sums of kept columns, so they add no information that is not already available.

DepositType can reflect payments made after confirmation. The regression experiment retained it. The team reports that excluding it changed validation R² by less than 0.01. That does not prove booking-time availability. Verify timestamps or retrain without this field before deployment.

ArrivalDateYear is available at booking time but only spans 2015 to 2017, so tree models cannot extrapolate beyond those years. It helps within the observed period and would not generalise to a future year.

### How the stages are separated

Duplicate rows share a content hash, and the 70/15/15 split is made on those hashes, so a row and its copy always stay in the same partition. The one extreme ADR row is removed after the split using a fixed cutoff, applied identically to all three partitions, so no threshold is computed from validation or test data.

The preprocessor is a step inside each pipeline, so imputation values, scaling statistics and one-hot categories are learned from training rows only, and inside cross-validation from the training part of each fold. Cross-validation during tuning uses GroupKFold on the same row hashes, so duplicates cannot straddle a fold boundary.

All tuning and model comparison use the validation set and the training folds. The test partition is scored once per saved pipeline after the model choice is made, and nothing is changed afterwards.

## Inference

`single_prediction_reg.py` exposes `predict_adr(features, model_name)`, which takes one booking as a dictionary of the 20 raw input features, rebuilds TotalNights and TotalGuests, and returns the predicted ADR from a saved pipeline (tuned XGBoost by default). Omitted features fall back to defaults and unknown feature names raise an error. It can be imported by other modules or run from the command line.

```python
from src.single_prediction_reg import predict_adr

predict_adr({"LeadTime": 45, "ArrivalDateMonth": "August", "ArrivalDateWeekNumber": 33})
```

As a sanity check, the same booking (two adults, four nights, booked 45 days ahead through an online travel agency) was priced in two seasons, with every other feature unchanged.

| Arrival | Week number | Predicted ADR |
|---|---|---|
| Mid-August | 33 | 150.47 |
| Mid-January | 3 | 87.98 |

The prediction drops by about 40% outside peak season, which aligns with the realistic seasonal pattern shown in the dataset.

## Artifacts

Every model is saved as a fitted pipeline in `artifacts/` as `reg_<model>_baseline.pkl` and, where tuned, `reg_<model>_tuned.pkl`. `eval_reg_artifacts.py` loads them, scores all models on validation, and scores a single chosen model on the test partition with the `--final` flag.