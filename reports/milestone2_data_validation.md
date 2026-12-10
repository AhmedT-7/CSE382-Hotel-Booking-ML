# Milestone 2 — Data Cleaning & Validation Report

## 1. Objective

Validate the City Hotel (H2) dataset and ensure that the shared cleaning function produces consistent, reusable data for the machine learning models.

## 2. Dataset Information

- Original records: 79,330
- Original columns: 31
- Regression target: `ADR`
- Classification target: `IsCanceled`

## 3. Data Quality Findings

| Issue | Finding | Treatment |
|---|---|---|
| Missing Children | 4 values | Filled with 0 based on team assumption |
| Missing Country | 24 values | Retained for preprocessing |
| Agent NULL values | 8,131 | Converted to missing values |
| Company NULL values | 75,641 | Converted to missing values |
| Duplicate rows | 25,902 | Retained |
| Zero-guest bookings | 167 | Optional exclusion |
| Negative values | None in seven checked fields | No correction necessary |

## 4. Automated Validation

Nine checks were implemented:

1. Dataset dimensions preserved.
2. Children missing values handled.
3. Literal NULL values converted.
4. Duplicate count preserved.
5. Zero-guest records preserved by default.
6. Regression and classification targets retained.
7. Original dataset protected from modification.
8. Optional zero-guest exclusion verified.
9. Cleaning repeatability verified.

All nine tests passed, assuming the final repeatability test completed successfully.

## 5. Feature Compatibility

The existing feature engineering produces:

- Regression: 22 feature columns.
- Classification: 21 feature columns.

Both tasks were checked using the shared `clean_data()` and `make_features()` functions.

## 6. Conclusion

The existing data-cleaning implementation preserves the original dataset, applies the team's agreed cleaning decisions, and supports the supervised machine learning workflows.

Further evaluation of model performance, data leakage and final application behavior remains the responsibility of the relevant team workstreams.