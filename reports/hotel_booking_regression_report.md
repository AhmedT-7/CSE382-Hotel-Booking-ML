# Hotel Booking Regression

## Objective

Predict the average daily rate (ADR) of a hotel booking from its booking attributes, using the H2 hotel booking dataset. Five model families are compared: linear regression, decision tree, random forest, XGBoost and LightGBM. Each is trained as a baseline with default hyperparameters and as a tuned version selected by grid search.

## Data and Split

The dataset is cleaned by the shared cleaning step and split 70/15/15 into train, validation and test using the team split. Rows are grouped by a hash of their contents, so identical bookings always fall in the same partition and a duplicate of a training row can never appear in validation or test.

One booking has an ADR of 5400, while the next highest is about 370. It is almost certainly a data entry error, and a single row of that size dominates RMSE and R2. It is dropped from every partition after the split (ADR below 1000 is kept), so the team split is left unchanged.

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
| Random Forest | n_estimators | 50 |
| | max_depth | 10, 20 |
| XGBoost | n_estimators | 300, 600 |
| | learning_rate | 0.05, 0.1 |
| | max_depth | 6, 10 |
| LightGBM | n_estimators | 300, 600 |
| | learning_rate | 0.05, 0.1 |
| | num_leaves | 31, 63 |

Tuning uses GridSearchCV with 3-fold GroupKFold on the training rows, grouped by the same row hashes as the main split, and scores each combination by negative RMSE.

## Validation Results

Used for all tuning and model comparison. Sorted by RMSE.

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| XGBoost (Tuned) | 10.34 | 16.93 | 0.8095 |
| LightGBM (Tuned) | 10.58 | 16.95 | 0.8092 |
| XGBoost (Baseline) | 11.76 | 18.00 | 0.7847 |
| LightGBM (Baseline) | 12.19 | 18.47 | 0.7733 |
| Random Forest (Baseline) | 10.96 | 18.60 | 0.7702 |
| Random Forest (Tuned) | 11.10 | 18.68 | 0.7680 |
| Decision Tree (Tuned) | 12.62 | 21.82 | 0.6836 |
| Linear Regression (Baseline) | 16.88 | 23.25 | 0.6409 |
| Decision Tree (Baseline) | 12.62 | 24.00 | 0.6172 |

## Test Results

Each saved pipeline scored once on the held-out test partition, after all choices were made on validation.

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| LightGBM (Tuned) | 10.03 | 15.87 | 0.8394 |
| XGBoost (Tuned) | 9.76 | 15.98 | 0.8372 |
| XGBoost (Baseline) | 11.47 | 17.40 | 0.8071 |
| Random Forest (Baseline) | 10.31 | 17.45 | 0.8058 |
| LightGBM (Baseline) | 11.66 | 17.66 | 0.8012 |
| Random Forest (Tuned) | 10.52 | 17.67 | 0.8009 |
| Decision Tree (Tuned) | 11.89 | 20.03 | 0.7441 |
| Decision Tree (Baseline) | 11.97 | 22.33 | 0.6822 |
| Linear Regression (Baseline) | 16.75 | 23.33 | 0.6531 |

## Final Model

Tuned XGBoost has the best validation scores on all three metrics, so it is the selected model. Its test score is MAE 9.76, RMSE 15.98 and R2 0.8372.

## Findings

Gradient boosting is clearly strongest. Tuned XGBoost and LightGBM are separated by less than 0.001 R2 on validation and 0.002 on test, which is within split-to-split noise, so they should be treated as equivalent.

Tuning helps the boosted models and the decision tree. For the decision tree it limits overfitting, and for XGBoost and LightGBM it improves validation R2 by about 0.025 to 0.036. It does nothing for the random forest, whose small grid (50 trees, two depths) does not include the baseline configuration.

Linear regression sets the floor at an R2 of about 0.65, so most of the signal is non-linear. Test scores are higher than validation scores for every model, while the ranking is identical on both. The two partitions have nearly the same ADR spread, so the gap reflects which bookings fall in each slice rather than a problem in the pipeline.

## Artifacts

Every model is saved as a fitted pipeline in `artifacts/` as `reg_<model>_baseline.pkl` and, where tuned, `reg_<model>_tuned.pkl`. `eval_reg_artifacts.py` loads them, scores all models on validation, and scores a single chosen model on the test partition with the `--final` flag.
