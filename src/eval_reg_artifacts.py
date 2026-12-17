import argparse
import time
import warnings
from pathlib import Path
import matplotlib.pyplot as plt

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from cleaning import clean_data
from preprocessing import prepare_supervised_data

warnings.filterwarnings("ignore", message="X does not have valid feature names")


def score(model, X, y):
    start = time.perf_counter()
    pred = model.predict(X)
    elapsed = time.perf_counter() - start
    return {
        "MAE": mean_absolute_error(y, pred),
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "R2": r2_score(y, pred),
        "Predict_s": elapsed,
    }


def label(path):

    stem = path.stem.removeprefix("reg_")
    name, _, kind = stem.rpartition("_")
    return f"{name.replace('_', ' ').title()} ({kind.title()})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent.parent
    reg_outputs_dir = project_dir / "outputs" / "regression"
    artifacts_dir = project_dir / "artifacts"

    df = clean_data(pd.read_csv(project_dir / "data" / "H2.csv"))
    splits, _ = prepare_supervised_data(df, "regression")

    keep_val = splits["y_val"] < 1000
    keep_test = splits["y_test"] < 1000
    X_val, y_val = splits["X_val"][keep_val], splits["y_val"][keep_val]
    X_test, y_test = splits["X_test"][keep_test], splits["y_test"][keep_test]

    if args.final:
        model = joblib.load(artifacts_dir / args.final)
        res = score(model, X_test, y_test)
        print(f"\nFINAL TEST SCORE for {args.final}")
        print(f"MAE: {res['MAE']:.4f} | RMSE: {res['RMSE']:.4f} | R2: {res['R2']:.4f}")
        return

    rows = []
    for pkl in sorted(artifacts_dir.glob("reg_*.pkl")):
        model = joblib.load(pkl)
        rows.append({"Model": label(pkl), "File": pkl.name, **score(model, X_val, y_val)})

    table = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    print("\n" + "=" * 72)
    print("VALIDATION RESULTS (sorted by RMSE)")
    print("=" * 72)
    print(table.drop(columns="File").to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    table.to_csv(reg_outputs_dir / "validation_results.csv", index=False)

    plot_df = table.sort_values("RMSE", ascending=False)
    plt.figure(figsize=(9, 5))
    plt.barh(plot_df["Model"], plot_df["RMSE"])
    plt.xlabel("Validation RMSE (lower is better)")
    plt.tight_layout()
    plt.savefig(reg_outputs_dir / "regression_rmse.png", dpi=150)
    plt.show()
    plt.close()
    best = table.iloc[0]
    print(f"\nBest on validation: {best['Model']}")


if __name__ == "__main__":
    main()