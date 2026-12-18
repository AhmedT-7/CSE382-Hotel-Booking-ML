from pathlib import Path
import pandas as pd

from cleaning import clean_data
from features import make_features


def run_validation_tests(original_df, cleaned_df):
    print("\n===== AUTOMATED VALIDATION TESTS =====")

    # Test 1: Cleaning must preserve the original dataset
    assert original_df.shape == cleaned_df.shape, (
        "Cleaning unexpectedly changed dataset dimensions"
    )
    print("PASS: Dataset dimensions preserved")

    # Test 2: Missing Children values must be handled
    assert cleaned_df["Children"].isna().sum() == 0, (
        "Children still contains missing values"
    )
    print("PASS: Children missing values handled")

    # Test 3: NULL strings must be converted to missing values
    for column in ["Agent", "Company"]:
        null_count = (
            cleaned_df[column]
            .astype("string")
            .str.strip()
            .str.upper()
            .eq("NULL")
            .sum()
        )

        assert null_count == 0, (
            f"{column} still contains literal NULL values"
        )

    print("PASS: Agent and Company NULL strings converted")

    # Test 4: Duplicates must be preserved by default
    assert (
        original_df.duplicated().sum()
        == cleaned_df.duplicated().sum()
    ), "Duplicate count changed unexpectedly"

    print("PASS: Duplicate records preserved")

    # Test 5: Zero-guest bookings must be preserved by default
    zero_guests = (
        (cleaned_df["Adults"] == 0) &
        (cleaned_df["Children"] == 0) &
        (cleaned_df["Babies"] == 0)
    )

    assert zero_guests.sum() == 167, (
        "Unexpected number of zero-guest bookings"
    )

    print("PASS: Zero-guest bookings preserved")

    # Test 6: Check required model targets
    assert "ADR" in cleaned_df.columns
    assert "IsCanceled" in cleaned_df.columns

    print("PASS: Regression and classification targets present")


    # Test 7: Cleaning must not modify the original dataset
    original_copy = original_df.copy(deep=True)

    clean_data(original_df)

    pd.testing.assert_frame_equal(
        original_df,
        original_copy
    )

    print("PASS: Original dataset remains unchanged")

    # Test 8: Optional zero-guest removal
    filtered_df = clean_data(
        original_df,
        remove_zero_guests=True
    )

    assert len(filtered_df) == len(original_df) - 167, (
        "Incorrect number of rows removed"
    )

    remaining_zero_guests = (
        (filtered_df["Adults"] == 0) &
        (filtered_df["Children"] == 0) &
        (filtered_df["Babies"] == 0)
    )

    assert remaining_zero_guests.sum() == 0, (
        "Zero-guest bookings still present"
    )

    print("PASS: Optional zero-guest filtering works")

    # Test 9: Cleaning should produce the same result twice
    cleaned_once = clean_data(original_df)
    cleaned_twice = clean_data(cleaned_once)

    pd.testing.assert_frame_equal(
        cleaned_once,
        cleaned_twice
    )

    print("PASS: Cleaning is repeatable")

    print("\nALL AUTOMATED TESTS PASSED")


def validate_data(df):
    print("\n===== DATA VALIDATION =====")

    # Check dataset dimensions
    print("\nDataset shape:", df.shape)

    # Check missing values
    print("\nMissing values:")
    print(df.isna().sum()[df.isna().sum() > 0])

    # Check duplicates
    print("\nDuplicate rows:", df.duplicated().sum())

    # Check invalid negative values
    columns = [
        "ADR",
        "LeadTime",
        "Adults",
        "Children",
        "Babies",
        "StaysInWeekendNights",
        "StaysInWeekNights"
    ]

    print("\nNegative values:")
    for column in columns:
        count = (df[column] < 0).sum()
        print(f"{column}: {count}")

    # Check zero-guest bookings
    zero_guests = (
        (df["Adults"] == 0) &
        (df["Children"] == 0) &
        (df["Babies"] == 0)
    )

    print("\nZero-guest bookings:", zero_guests.sum())

def main():
    project_dir = Path(__file__).resolve().parent.parent
    data_path = project_dir / "data" / "H2.csv"

    # Load original dataset
    original_df = pd.read_csv(data_path)

    # Apply cleaning FIRST
    cleaned_df = clean_data(original_df)

    # Run automated validation tests
    run_validation_tests(original_df, cleaned_df)

    # Validate both datasets
    print("\nORIGINAL DATASET")
    validate_data(original_df)

    print("\nCLEANED DATASET")
    validate_data(cleaned_df)

    # Check regression and classification features
    for task in ["regression", "classification"]:
        X, y = make_features(cleaned_df, task)

        print(f"\n{task.upper()} FEATURES")
        print("Feature shape:", X.shape)
        print("Target shape:", y.shape)
        print("Target:", y.name)

    print("\nDATA VALIDATION COMPLETED")


if __name__ == "__main__":
    main()
