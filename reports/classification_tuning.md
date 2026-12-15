# Cancellation Classification: Tuning, Selection and Test Results

Run: `python src/tune_classification.py`

## Protocol

- Split: the team's shared split from `preprocessing.py`, about 70% train, 15% validation, 15% test, seed 42, with identical cleaned rows kept together. It gives 55,920 training, 12,054 validation and 11,356 test bookings, the same test rows every team member uses. The split was not changed.
- Preprocessing is inside each model pipeline, so it is fitted on training data only.
- Tuning: randomized search, 6 settings per model, 3-fold stratified grouped cross-validation, scored by F1 of the canceled class. Folds group rows by their model inputs, which is stricter than the shared `groups_train` (identical full rows): bookings with identical inputs never fall in both the fitting and the checking part of a fold.
- The RBF SVM is trained on a stratified subset of 5,000 rows, in both versions, because of its training cost.
- **Selection rule:** highest validation F1. The model is chosen before the test set is scored, and nothing is changed after seeing test results.

## Search spaces and best settings

| Model | Search space | Best settings |
|---|---|---|
| Logistic Regression | C: 0.1, 1, 10; class_weight: None, balanced | C=10, class_weight=balanced |
| Random Forest | n_estimators: 100, 200; max_depth: None, 20; min_samples_leaf: 1, 5; class_weight: None, balanced_subsample | n_estimators=100, max_depth=20, min_samples_leaf=5, class_weight=balanced_subsample |
| RBF SVM | C: 0.1, 1, 10; gamma: scale, auto; class_weight: None, balanced | C=10, gamma=scale, class_weight=balanced |

The tuned SVM is wrapped in `CalibratedClassifierCV` so it can output probabilities.

## Cross-validation and training time

Training time is one fit of the final settings and depends on the computer.

| Model | Version | CV F1 | Training seconds |
|---|---|---:|---:|
| Logistic Regression | baseline | 0.6531 | 0.78 |
| Logistic Regression | tuned | 0.6832 | 0.56 |
| Random Forest | baseline | 0.6960 | 0.97 |
| Random Forest | tuned | 0.7117 | 0.98 |
| RBF SVM | baseline | 0.6356 | 0.57 |
| RBF SVM | tuned | 0.6775 | 2.20 |

## Validation results

| Model | Version | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | baseline | 0.7724 | 0.9209 | 0.5013 | 0.6492 | 0.8199 | 0.8201 |
| Logistic Regression | tuned | 0.7684 | 0.8044 | 0.5929 | 0.6827 | 0.8202 | 0.8202 |
| Random Forest | baseline | 0.7679 | 0.7600 | 0.6541 | 0.7031 | 0.8311 | 0.8249 |
| **Random Forest** | **tuned** | **0.7759** | **0.7665** | **0.6713** | **0.7157** | **0.8529** | **0.8462** |
| RBF SVM | baseline | 0.7748 | 0.9788 | 0.4744 | 0.6391 | 0.8146 | 0.8245 |
| RBF SVM | tuned | 0.7591 | 0.7572 | 0.6280 | 0.6866 | 0.8200 | 0.8163 |

## Final test results

| Model | Version | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | baseline | 0.7615 | 0.9090 | 0.4271 | 0.5812 | 0.7964 | 0.7768 |
| Logistic Regression | tuned | 0.7577 | 0.7659 | 0.5392 | 0.6329 | 0.7959 | 0.7762 |
| Random Forest | baseline | 0.7596 | 0.7287 | 0.6045 | 0.6608 | 0.8066 | 0.7850 |
| **Random Forest** | **tuned** | **0.7659** | **0.7337** | **0.6208** | **0.6726** | **0.8296** | **0.8057** |
| RBF SVM | baseline | 0.7561 | 0.9568 | 0.3878 | 0.5519 | 0.7830 | 0.7694 |
| RBF SVM | tuned | 0.7383 | 0.6950 | 0.5781 | 0.6312 | 0.7843 | 0.7574 |

Confusion matrix counts for every model are in `outputs/classification/model_comparison.csv`.

![Confusion matrices on the test set](../outputs/classification/confusion_matrices.png)

![ROC curves on the test set](../outputs/classification/roc_curves.png)

## Interpretation

- **Selected model: tuned Random Forest.** It has the highest validation F1 (0.7157), ROC-AUC and PR-AUC.
- Tuning raised F1 for all three models, mainly by raising recall. Balanced class weights trade some precision for catching more cancellations, so accuracy fell for Logistic Regression and the SVM.
- Test scores are lower than validation scores (F1 0.67 against 0.72). The test split has fewer cancellations (38.7%, against 42.3% in training), which is one likely reason.

## Most important inputs

Permutation importance on the validation set: each input is shuffled in turn and the drop in F1 of the selected model is measured (3 repeats). Results are in `outputs/classification/feature_importance.csv`.

| Input | F1 drop |
|---|---:|
| DepositType | 0.199 |
| PreviousCancellations | 0.047 |
| MarketSegment | 0.041 |
| LeadTime | 0.031 |
| CustomerType | 0.026 |
| Meal | 0.018 |

![Most important inputs](../outputs/classification/feature_importance.png)

`DepositType` is by far the most important input, so its leakage check below matters.

## Comparison with the PCA and LDA experiments

Member 6 compared Logistic Regression on original, PCA and LDA features on the same split (`reports/member6_milestone2.md`). Its original-feature validation scores equal the Logistic Regression baseline above (accuracy 0.7724, F1 0.6492, ROC-AUC 0.8199), which confirms both used the same data and split.

| Classifier | Test F1 | Test ROC-AUC |
|---|---:|---:|
| Logistic Regression + LDA (Member 6) | 0.6053 | 0.7899 |
| Logistic Regression baseline | 0.5812 | 0.7964 |
| Random Forest, tuned (selected here) | 0.6726 | 0.8296 |

Dimensionality reduction did not beat the tuned Random Forest, so the Random Forest is the stronger candidate for deployment.

## Real-time prediction

`python src/classification.py predict` asks for one booking and uses the saved model `artifacts/classification_model.joblib` without retraining. A graphical interface or `main.py` can import it (`from src.classification import load_model, predict_booking`), call `load_model()` once and then `predict_booking(booking, saved)`. The booking can be a dictionary like `example_booking.json`: extra fields such as `Country` are ignored and text padded with spaces is accepted. It returns `canceled`, `probability` and the model name.

## Cancellation leakage audit

**Prediction point:** when a new booking is first made (assumed). The dataset article (António, Almeida and Nunes, 2019, Table 1 and text) says the values were taken as of the day before arrival, and some fields are derived from other tables. "Booking time" is therefore an assumption, which the checks below test.

### Inputs used

| Inputs | Why available at that point |
|---|---|
| LeadTime, ArrivalDateYear, ArrivalDateMonth, ArrivalDateWeekNumber, ArrivalDateDayOfMonth | Known from the requested arrival date and the booking date |
| StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies | Part of the booking request |
| Meal, ReservedRoomType | Chosen when booking |
| MarketSegment, DistributionChannel, CustomerType | Describe how the booking was made (CustomerType may be revised later) |
| IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled | Guest history from before this booking |
| DepositType | Deposit arrangement; see the check below |
| TotalNights, TotalGuests | Sums of the inputs above |

### Inputs excluded

| Inputs | Reason |
|---|---|
| ReservationStatus, ReservationStatusDate | Record the outcome itself |
| AssignedRoomType, BookingChanges, DaysInWaitingList | Set or changed after the booking is made |
| RequiredCarParkingSpaces, TotalOfSpecialRequests | Can change after the booking is made |
| Country | Often corrected at check-in, so it can reveal that the guest arrived |
| ADR | Final rate can change with the stay; it is also the regression target |
| Agent, Company | Identifiers with many values; Company is mostly missing |

### DepositType check

99.8% of "Non Refund" bookings in the data were canceled, which is unusual. According to the dataset article, `DepositType` is not a booking-form field: it is calculated from the payments recorded before the booking's arrival or cancellation date. So it may reflect payments made after the booking, and it is the most important input of the model (see above). The selected model was therefore also trained without it:

| Inputs | Validation F1 | Validation recall | Validation ROC-AUC |
|---|---:|---:|---:|
| With DepositType | 0.7157 | 0.6713 | 0.8529 |
| Without DepositType | 0.6912 | 0.6436 | 0.8301 |

The model still works without it, with a small loss (F1 down by 0.025). It is kept in the shared feature list for consistency with the other tasks, because a hotel normally knows the deposit terms when a booking is made, but this is a known risk and the without-DepositType scores are the conservative figures. The article also says guest details such as nationality are often learned only at check-in and that booking attributes can change later, which supports excluding `Country`, `AssignedRoomType` and `BookingChanges`.

This agrees with the shared audit in `reports/preprocessing_leakage_audit.md`: the same features, `Country` and `ADR` excluded for cancellation, and no extra log feature for lead time.

### Known limitations

H2 is a historical extract, not an event log, so it cannot be verified that every kept field still holds its value from the moment of booking. Deposit type, room type and party size can be amended later. The `DepositType` check above is the test for this.

The train/validation/test split groups rows that are identical in all columns. Rows with identical model inputs that differ in an excluded column can still fall on both sides. This was measured: 19.2% of validation rows (2,313) and 20.0% of test rows (2,274) have the same model inputs as some training row, and the training copies agree with the row's label only about 60% of the time. These rows are not easier: on the test set the selected model scores F1 0.587 and ROC-AUC 0.775 on them, against F1 0.685 and ROC-AUC 0.834 on rows whose inputs never appear in training. The overlap therefore does not make the reported scores look better. Cross-validation during tuning groups rows by model inputs and does not have this issue.
