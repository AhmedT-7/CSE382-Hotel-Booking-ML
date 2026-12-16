from pathlib import Path
import numpy as np
import pandas as pd
try:
    from .cleaning import clean_data
except ImportError:
    from cleaning import clean_data

COMMON_FEATURES = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateMonth",
    "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children",
    "Babies", "Meal", "MarketSegment", "DistributionChannel",
    "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "ReservedRoomType",
    "DepositType", "CustomerType"
]
REGRESSION_FEATURES = COMMON_FEATURES + ["Country"]
# Keep DepositType for regression; exclude it from cancellation prediction.
CLASSIFICATION_FEATURES = [
    col for col in COMMON_FEATURES if col != "DepositType"
]

FEATURES = {"regression": REGRESSION_FEATURES, "classification": CLASSIFICATION_FEATURES}
TARGETS = {"regression": "ADR", "classification": "IsCanceled"}
CATEGORICAL_COLUMNS = {
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment",
    "DistributionChannel", "ReservedRoomType", "DepositType",
    "CustomerType"
}


def make_input_features(df, task):
    """Same deterministic transformation for training and unseen bookings."""
    if task not in FEATURES:
        raise ValueError("Use regression or classification")
    data = df.copy()
    data.columns = data.columns.str.strip()
    columns = FEATURES[task]
    missing = [col for col in columns if col not in data.columns]
    if missing:
        raise ValueError("Missing columns: " + str(missing))
    X = data[columns].copy()
    for col in columns:
        if col in CATEGORICAL_COLUMNS:
            values = X[col].astype("string").str.strip()
            values = values.mask(values.isin(["NULL", ""]))
            X[col] = values.astype(object).where(values.notna(), np.nan)
        else:
            X[col] = pd.to_numeric(X[col], errors="raise")
    X["Children"] = X["Children"].fillna(0)
    # Keep these features for compatibility with the original supervised models.
    X["TotalNights"] = X["StaysInWeekendNights"] + X["StaysInWeekNights"]
    X["TotalGuests"] = X["Adults"] + X["Children"] + X["Babies"]
    return X


def make_features(df, task):
    """Existing supervised interface retained for the team's model scripts."""
    if task not in TARGETS:
        raise ValueError("Use regression or classification")
    data = df.copy()
    data.columns = data.columns.str.strip()
    target = TARGETS[task]
    if target not in data.columns:
        raise ValueError("Missing target: " + target)
    return make_input_features(data, task), data[target].copy()


if __name__ == "__main__":
    df = clean_data(pd.read_csv(Path(__file__).resolve().parent.parent /
                                "data" / "H2.csv"))
    for task in TARGETS:
        X, y = make_features(df, task)
        print(task, X.shape, y.name, X.columns.tolist())
