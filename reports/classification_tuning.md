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
| Logistic Regression | C: 0.1, 1, 10; class_weight: None, balanced | C=0.1, class_weight=balanced |
| Random Forest | n_estimators: 100, 200; max_depth: None, 20; min_samples_leaf: 1, 5; class_weight: None, balanced_subsample | n_estimators=200, max_depth=None, min_samples_leaf=5, class_weight=balanced_subsample |
| RBF SVM | C: 0.1, 1, 10; gamma: scale, auto; class_weight: None, balanced | C=10, gamma=auto, class_weight=None |

The tuned SVM is wrapped in `CalibratedClassifierCV` so it can output probabilities.

## Cross-validation and training time

Training time is one fit of the final settings and depends on the computer.

| Model | Version | CV F1 | Training seconds |
|---|---|---:|---:|
| Logistic Regression | baseline | 0.6265 | 0.75 |
| Logistic Regression | tuned | 0.6462 | 0.46 |
| Random Forest | baseline | 0.6440 | 0.96 |
| Random Forest | tuned | 0.6887 | 1.75 |
| RBF SVM | baseline | 0.6198 | 0.60 |
| RBF SVM | tuned | 0.6481 | 2.26 |

## Validation results

| Model | Version | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | baseline | 0.7344 | 0.7658 | 0.5299 | 0.6264 | 0.7782 | 0.7690 |
| Logistic Regression | tuned | 0.7111 | 0.6651 | 0.6294 | 0.6468 | 0.7783 | 0.7685 |
| Random Forest | baseline | 0.7402 | 0.7429 | 0.5836 | 0.6537 | 0.7983 | 0.7680 |
| **Random Forest** | **tuned** | **0.7620** | **0.7561** | **0.6401** | **0.6933** | **0.8290** | **0.8198** |
| RBF SVM | baseline | 0.7543 | 0.8781 | 0.4821 | 0.6225 | 0.7935 | 0.7963 |
| RBF SVM | tuned | 0.7491 | 0.8107 | 0.5258 | 0.6378 | 0.7993 | 0.7994 |

## Final test results

| Model | Version | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | baseline | 0.7273 | 0.7213 | 0.4824 | 0.5781 | 0.7651 | 0.7311 |
| Logistic Regression | tuned | 0.7043 | 0.6218 | 0.6040 | 0.6128 | 0.7649 | 0.7303 |
| Random Forest | baseline | 0.7441 | 0.7131 | 0.5679 | 0.6322 | 0.7893 | 0.7534 |
| **Random Forest** | **tuned** | **0.7538** | **0.7161** | **0.6038** | **0.6552** | **0.8125** | **0.7818** |
| RBF SVM | baseline | 0.7454 | 0.8336 | 0.4283 | 0.5659 | 0.7739 | 0.7495 |
| RBF SVM | tuned | 0.7422 | 0.7605 | 0.4881 | 0.5946 | 0.7766 | 0.7512 |

Confusion matrix counts for every model are in `outputs/classification/model_comparison.csv`.

![Confusion matrices on the test set](../outputs/classification/confusion_matrices.png)

![ROC curves on the test set](../outputs/classification/roc_curves.png)

## Interpretation

- **Selected model: tuned Random Forest.** It has the highest validation F1 (0.6933), ROC-AUC and PR-AUC.
- Tuning raised F1 for all three models, mainly by raising recall. That traded away some precision, so accuracy fell for Logistic Regression and the SVM.
- Test scores are lower than validation scores (F1 0.66 against 0.69). The test split has fewer cancellations (38.7%, against 42.3% in training), which is one likely reason.
- An earlier run that included `DepositType` had already been scored on the test set. The input was removed because of how it is recorded (see the leakage audit), not to change a score, and the change lowers the scores.

## Most important inputs

Permutation importance on the validation set: each input is shuffled in turn and the drop in F1 of the selected model is measured (3 repeats). Results are in `outputs/classification/feature_importance.csv`.

| Input | F1 drop |
|---|---:|
| CustomerType | 0.098 |
| LeadTime | 0.074 |
| PreviousCancellations | 0.066 |
| MarketSegment | 0.059 |
| ArrivalDateYear | 0.018 |
| Meal | 0.017 |

![Most important inputs](../outputs/classification/feature_importance.png)

## Comparison with the PCA and LDA experiments

Member 6 compared Logistic Regression on original, PCA and LDA features on the same split (`reports/member6_milestone2.md`). Those experiments still include `DepositType`, so they have one input more than the models here.

| Classifier | Uses DepositType | Test F1 | Test ROC-AUC |
|---|---|---:|---:|
| Logistic Regression + LDA (Member 6) | yes | 0.6053 | 0.7899 |
| Logistic Regression baseline | no | 0.5781 | 0.7651 |
| Random Forest, tuned (selected here) | no | 0.6552 | 0.8125 |

The tuned Random Forest scores higher even with one input fewer, so it is the stronger candidate for deployment.

## Real-time prediction

`python src/classification.py predict` asks for one booking and uses the saved model `artifacts/classification_model.joblib` without retraining. A graphical interface or `main.py` can import it (`from src.classification import load_model, predict_booking`), call `load_model()` once and then `predict_booking(booking, saved)`. The booking can be a dictionary like `example_booking.json`: extra fields such as `Country` and `DepositType` are ignored and text padded with spaces is accepted. It returns `canceled`, `probability` and the model name.

## Cancellation leakage audit

**Prediction point:** when a new booking is first made (assumed). The dataset article (António, Almeida and Nunes, 2019, Table 1 and text) says the values were taken as of the day before arrival, and some fields are derived from other tables. "Booking time" is therefore an assumption for the fields that are kept.

### Inputs used

| Inputs | Why available at that point |
|---|---|
| LeadTime, ArrivalDateYear, ArrivalDateMonth, ArrivalDateWeekNumber, ArrivalDateDayOfMonth | Known from the requested arrival date and the booking date |
| StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies | Part of the booking request |
| Meal, ReservedRoomType | Chosen when booking |
| MarketSegment, DistributionChannel, CustomerType | Describe how the booking was made (CustomerType may be revised later) |
| IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled | Guest history from before this booking |
| TotalNights, TotalGuests | Sums of the inputs above |

### Inputs excluded

| Inputs | Reason |
|---|---|
| ReservationStatus, ReservationStatusDate | Record the outcome itself |
| DepositType | Calculated from payments recorded before arrival or cancellation (see below) |
| AssignedRoomType, BookingChanges, DaysInWaitingList | Set or changed after the booking is made |
| RequiredCarParkingSpaces, TotalOfSpecialRequests | Can change after the booking is made |
| Country | Often corrected at check-in, so it can reveal that the guest arrived |
| ADR | Final rate can change with the stay; it is also the regression target |
| Agent, Company | Identifiers with many values; Company is mostly missing |

### Why DepositType is excluded

According to the dataset article, `DepositType` is not a booking-form field: it is calculated from the payments recorded before the booking's arrival or cancellation date, so it may not exist yet when the booking is made. In the data 99.8% of "Non Refund" bookings were canceled, which is unusual. The selected model was also trained with it, to show what it would have added:

| Inputs | Validation F1 | Validation recall | Validation ROC-AUC |
|---|---:|---:|---:|
| Without DepositType (used) | 0.6933 | 0.6401 | 0.8290 |
| With DepositType | 0.7104 | 0.6602 | 0.8531 |

The loss is small (F1 0.017), so the safer choice was taken. The article also says guest details such as nationality are often learned only at check-in and that booking attributes can change later, which supports excluding `Country`, `AssignedRoomType` and `BookingChanges`.

This differs from the shared audit in `reports/preprocessing_leakage_audit.md` in one input: the classifier here also drops `DepositType`. The shared feature list was not changed; the column is removed in `src/classification.py`.

### Known limitations

H2 is a historical extract, not an event log, so it cannot be verified that every kept field still holds its value from the moment of booking. Customer type, room type and party size can be amended later.

The train/validation/test split groups rows that are identical in all columns. Rows with identical model inputs that differ in an excluded column can still fall on both sides. This was measured: 19.2% of validation rows (2,316) and 20.5% of test rows (2,333) have the same model inputs as some training row, and the training copies agree with the row's label only about 60% of the time. These rows are not easier: on the test set the selected model scores F1 0.588 and ROC-AUC 0.757 on them, against F1 0.667 and ROC-AUC 0.819 on rows whose inputs never appear in training. The overlap therefore does not make the reported scores look better. Cross-validation during tuning groups rows by model inputs and does not have this issue.
