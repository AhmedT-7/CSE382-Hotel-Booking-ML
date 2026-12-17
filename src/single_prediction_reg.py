import argparse
from pathlib import Path

import joblib
import pandas as pd

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
DEFAULT_MODEL = "reg_xgboost_tuned.pkl"

NUMERIC = {
    "LeadTime": 100,
    "ArrivalDateYear": 2017,
    "ArrivalDateWeekNumber": 26,
    "ArrivalDateDayOfMonth": 1,
    "StaysInWeekendNights": 1,
    "StaysInWeekNights": 2,
    "Adults": 2,
    "Children": 0,
    "Babies": 0,
    "IsRepeatedGuest": 0,
    "PreviousCancellations": 0,
    "PreviousBookingsNotCanceled": 0,
}

CATEGORICAL = {
    "ArrivalDateMonth": "July",
    "Meal": "BB",
    "MarketSegment": "Online TA",
    "DistributionChannel": "TA/TO",
    "ReservedRoomType": "A",
    "DepositType": "No Deposit",
    "CustomerType": "Transient",
    "Country": "PRT",
}

def load_model(model_name):
    return joblib.load(ARTIFACTS_DIR / model_name)


def predict_adr(features=None, model_name=DEFAULT_MODEL):
    features = features or {}

    unknown = set(features) - set(NUMERIC) - set(CATEGORICAL)
    if unknown:
        raise ValueError(f"Unknown features: {sorted(unknown)}")

    row = {**NUMERIC, **CATEGORICAL, **features}
    for name in NUMERIC:
        row[name] = float(row[name])

    row["TotalNights"] = row["StaysInWeekendNights"] + row["StaysInWeekNights"]
    row["TotalGuests"] = row["Adults"] + row["Children"] + row["Babies"]

    model = load_model(model_name)
    return float(model.predict(pd.DataFrame([row]))[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    for name, default in NUMERIC.items():
        parser.add_argument(f"--{name}", type=float, default=default)
    for name, default in CATEGORICAL.items():
        parser.add_argument(f"--{name}", default=default)
    args = parser.parse_args()

    features = {name: getattr(args, name) for name in [*NUMERIC, *CATEGORICAL]}
    prediction = predict_adr(features, args.model)

    print(f"Model: {args.model}")
    print(f"Predicted ADR: {prediction:.2f}")


if __name__ == "__main__":
    main()