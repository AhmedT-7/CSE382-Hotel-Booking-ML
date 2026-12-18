"""Cancellation classification: baseline models and real-time prediction.

python src/classification.py           train and report the untuned models
python src/classification.py predict   predict one booking with the saved model
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

# Works both as `python src/classification.py` and as `import src.classification`.
try:
    from .features import make_input_features
    from .cleaning import clean_data
    from .preprocessing import build_preprocessor, prepare_supervised_data
except ImportError:
    from features import make_input_features
    from cleaning import clean_data
    from preprocessing import build_preprocessor, prepare_supervised_data


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "artifacts" / "classification_model.joblib"

# One booking with every input the model needs. Used as the default answers.
EXAMPLE_BOOKING = {
    "LeadTime": 60,
    "ArrivalDateYear": 2017,
    "ArrivalDateMonth": "August",
    "ArrivalDateWeekNumber": 32,
    "ArrivalDateDayOfMonth": 10,
    "StaysInWeekendNights": 1,
    "StaysInWeekNights": 2,
    "Adults": 2,
    "Children": 0,
    "Babies": 0,
    "Meal": "BB",
    "MarketSegment": "Online TA",
    "DistributionChannel": "TA/TO",
    "IsRepeatedGuest": 0,
    "PreviousCancellations": 0,
    "PreviousBookingsNotCanceled": 0,
    "ReservedRoomType": "A",
    "CustomerType": "Transient",
}


def load_splits(keep_deposit_type=False):
    """The team's shared split. It cleans the data itself, so pass raw rows.

    DepositType is left out: it is calculated from payments recorded before
    arrival or cancellation, so it may not be known when the booking is made.
    """
    df = pd.read_csv(PROJECT_DIR / "data" / "H2.csv")
    splits, preprocessor = prepare_supervised_data(df, "classification")
    deposit = clean_data(df)["DepositType"]

    # The shared feature list may or may not contain DepositType, so handle both.
    for part in ("X_train", "X_val", "X_test"):
        X = splits[part].drop(columns="DepositType", errors="ignore")
        if keep_deposit_type:
            X = X.assign(DepositType=deposit.loc[X.index])
        splits[part] = X
    return splits, build_preprocessor(splits["X_train"])


def training_data(name, splits):
    """Training rows for a model. The SVM is too slow for all of them."""
    X_train = splits["X_train"]
    y_train = splits["y_train"]

    if name == "RBF SVM":
        X_train, _, y_train, _ = train_test_split(
            X_train,
            y_train,
            train_size=5000,
            stratify=y_train,
            random_state=42,
        )

    return X_train, y_train


def baseline_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=42, n_jobs=-1),
        "RBF SVM": SVC(kernel="rbf", random_state=42),
    }


def get_scores(model, X):
    """Scores for ROC-AUC. The untuned SVM has no probabilities."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def run_baseline():
    splits, preprocessor = load_splits()

    for name, classifier in baseline_models().items():
        print(f"\n===== {name} =====")

        X_train, y_train = training_data(name, splits)
        print("Training rows:", len(y_train))

        model = Pipeline(steps=[
            ("preprocessing", clone(preprocessor)),
            ("classifier", classifier),
        ])
        model.fit(X_train, y_train)

        actual = splits["y_val"]
        predicted = model.predict(splits["X_val"])

        print("Accuracy:", accuracy_score(actual, predicted))
        print("ROC-AUC:", roc_auc_score(actual, get_scores(model, splits["X_val"])))
        print("Confusion matrix:")
        print(confusion_matrix(actual, predicted))
        print("Detailed results:")
        print(classification_report(actual, predicted))


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "No saved model. Run: python src/tune_classification.py"
        )
    return joblib.load(MODEL_PATH)


def allowed_values(model):
    """Categories seen in training, for each text input."""
    preprocessor = model.named_steps["preprocessing"]
    columns = preprocessor.transformers_[1][2]
    encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    return {
        column: [str(value) for value in values]
        for column, values in zip(columns, encoder.categories_)
    }


def predict_booking(booking, saved=None):
    """Predict one booking. `booking` has the same keys as EXAMPLE_BOOKING.

    Extra keys (for example Country) are ignored, and text padded with spaces
    is accepted, so a raw row from H2.csv works. A GUI can call load_model()
    once and pass the result as `saved`.
    """
    saved = saved or load_model()
    model = saved["model"]

    booking = {
        key: value.strip() if isinstance(value, str) else value
        for key, value in booking.items()
    }

    # An unknown category would be silently ignored, so reject it here.
    for column, values in allowed_values(model).items():
        if column in booking and booking[column] not in values:
            raise ValueError(f"{column} must be one of: {', '.join(values)}")

    for column, value in booking.items():
        if isinstance(value, (int, float)) and value < 0:
            raise ValueError(f"{column} cannot be negative")

    # The team's feature builder for bookings that have no target column.
    # Older versions of the shared builder ask for DepositType, which the
    # model ignores. Harmless if the builder no longer asks for it.
    row = {"DepositType": "No Deposit", **booking}
    X = make_input_features(pd.DataFrame([row]), "classification")
    X = X[list(model.feature_names_in_)]  # only the inputs the model uses

    probability = None
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(X)[0, 1])

    return {
        "canceled": bool(model.predict(X)[0] == 1),
        "probability": probability,
        "model": saved["name"],
    }


def ask_booking(choices):
    print("Enter booking details. Press Enter to keep the value in [brackets].")
    booking = {}

    for column, default in EXAMPLE_BOOKING.items():
        if column in choices:
            print(f"  options: {', '.join(choices[column])}")

        while True:
            text = input(f"{column} [{default}]: ").strip()
            try:
                value = type(default)(text) if text else default
            except ValueError:
                print("  please type a whole number")
                continue

            if column in choices and value not in choices[column]:
                print("  not one of the options")
            elif isinstance(value, int) and value < 0:
                print("  cannot be negative")
            else:
                booking[column] = value
                break

    return booking


def run_prediction():
    try:
        saved = load_model()
    except FileNotFoundError as error:
        sys.exit(str(error))

    booking = ask_booking(allowed_values(saved["model"]))
    result = predict_booking(booking, saved)

    print("\nModel:", result["model"])
    print("Prediction:", "CANCELED" if result["canceled"] else "NOT canceled")
    if result["probability"] is not None:
        print(f"Cancellation probability: {result['probability']:.1%}")


if __name__ == "__main__":
    if sys.argv[1:] == ["predict"]:
        run_prediction()
    else:
        run_baseline()
