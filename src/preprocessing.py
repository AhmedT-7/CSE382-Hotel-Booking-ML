
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

try:
    from .cleaning import clean_data
    from .features import make_features, make_input_features
except ImportError:
    from cleaning import clean_data
    from features import make_features, make_input_features


RANDOM_STATE = 42


def split_data(X, y, groups):
    splitter1 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=RANDOM_STATE
    )

    train_idx, remaining_idx = next(
        splitter1.split(X, y, groups=groups)
    )

    splitter2 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=RANDOM_STATE
    )

    remaining_groups = groups.iloc[remaining_idx]

    val_local, test_local = next(
        splitter2.split(
            X.iloc[remaining_idx],
            groups=remaining_groups
        )
    )

    val_idx = remaining_idx[val_local]
    test_idx = remaining_idx[test_local]

    return {
        "X_train": X.iloc[train_idx].copy(),
        "X_val": X.iloc[val_idx].copy(),
        "X_test": X.iloc[test_idx].copy(),
        "y_train": y.iloc[train_idx].copy(),
        "y_val": y.iloc[val_idx].copy(),
        "y_test": y.iloc[test_idx].copy(),
        "groups_train": groups.iloc[train_idx].copy(),
        "groups_val": groups.iloc[val_idx].copy(),
        "groups_test": groups.iloc[test_idx].copy()
    }


def build_preprocessor(X, dense=False):
    numerical_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = [
        col for col in X.columns
        if col not in numerical_columns
    ]

    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Missing"
            )
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)
        )
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_columns),
            ("cat", categorical_pipeline, categorical_columns)
        ]
    )

    return preprocessor


def prepare_supervised_data(df, task, group_by="full_record"):
    if task not in ["regression", "classification"]:
        raise ValueError("Use regression or classification")

    df = clean_data(df)
    X, y = make_features(df, task)

    valid = y.notna()
    X = X.loc[valid].copy()
    y = y.loc[valid].copy()

    # Default preserves the Milestone 1 split. Predictor grouping is stricter,
    # but changes the holdout: use only if the team has not finalized its split.
    if group_by == "full_record":
        group_source = df.loc[valid].reset_index(drop=True)
    elif group_by == "predictors":
        group_source = X.reset_index(drop=True)
    else:
        raise ValueError("Unknown grouping strategy")
    groups = pd.util.hash_pandas_object(group_source, index=False)

    groups.index = X.index

    splits = split_data(X, y, groups)

    preprocessor = build_preprocessor(splits["X_train"])

    return splits, preprocessor


def build_model_pipeline(X_train, model, reduction=None):
    """Pass this entire pipeline to cross-validation/parameter search.

    PCA and LDA require dense input; use only when needed.
    """
    steps = [("preprocessor", build_preprocessor(X_train, dense=reduction is not None))]
    if reduction is not None:
        steps.append(("reduction", reduction))
    steps.append(("model", model))
    return Pipeline(steps)


def predict_booking(fitted_pipeline, booking, task):
    """Predict from a dictionary without ADR/IsCanceled or other target fields."""
    X = make_input_features(pd.DataFrame([booking]), task)
    return fitted_pipeline.predict(X)[0]


def main():
    project_dir = Path(__file__).resolve().parent.parent
    dataset_path = project_dir / "data" / "H2.csv"

    print("Loading hotel booking dataset...")

    df = pd.read_csv(dataset_path)
    df = clean_data(df)

    print("Dataset shape:", df.shape)

    for task in ["regression", "classification"]:
        print("\n-----------------------------")
        print("Task:", task)
        print("-----------------------------")

        splits, preprocessor = prepare_supervised_data(
            df, task
        )

        X_train = preprocessor.fit_transform(
            splits["X_train"]
        )

        X_val = preprocessor.transform(
            splits["X_val"]
        )



        print("Training shape:", X_train.shape)
        print("Validation shape:", X_val.shape)
        print("Held-out rows:", len(splits["X_test"]))

        if task == "classification":
            print("\nCancellation rates:")

            for name in ["train", "val"]:
                rate = splits["y_" + name].mean() * 100
                print(name, ":", round(rate, 2), "%")

        print("Preprocessing completed successfully!")

    print("\nAll preprocessing tasks completed.")


if __name__ == "__main__":
    main()
