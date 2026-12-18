"""Hotel Booking ML command-line application."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, recall_score, r2_score, roc_auc_score)

from src.member6_milestone2 import main as train
from src import classification
from src.features import make_input_features
from src.preprocessing import prepare_supervised_data

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/member6_milestone2"
ART = ROOT / "artifacts/member6_milestone2"


def winners():
    table = pd.read_csv(OUT / "validation.csv")
    clf = table.query("task == 'classification'").sort_values("f1", ascending=False, kind="stable")
    reg = table.query("task == 'regression'").sort_values("rmse", kind="stable")
    return {"classification": clf.iloc[0]["method"], "regression": reg.iloc[0]["method"]}


def load(task, method):
    path = ART / f"{task}_{method}.joblib"
    if not path.exists():
        raise SystemExit("Generate the fitted pipelines with: python main.py train")
    return joblib.load(path)


def evaluate():
    selected = winners()
    df = pd.read_csv(ROOT / "data/H2.csv")
    results = {}
    for task, method in selected.items():
        model = load(task, method)
        data, _ = prepare_supervised_data(df, task)
        X, y = data["X_test"], data["y_test"]
        p = model.predict(X)
        if task == "classification":
            scores = dict(accuracy=accuracy_score(y, p), precision=precision_score(y, p),
                          recall=recall_score(y, p), f1=f1_score(y, p),
                          roc_auc=roc_auc_score(y, model.predict_proba(X)[:, 1]),
                          confusion_matrix=confusion_matrix(y, p, labels=[0, 1]).tolist())
        else:
            scores = dict(mae=mean_absolute_error(y, p), rmse=np.sqrt(mean_squared_error(y, p)),
                          r2=r2_score(y, p))
        results[task] = dict(method=method, rows=len(y), **scores)
    result = json.dumps(results, indent=2)
    (OUT / "test.json").write_text(result, encoding="utf-8")
    print(result)


def predict(booking_path):
    reg_path = ROOT / "artifacts/reg_xgboost_tuned.pkl"
    if not reg_path.exists():
        raise SystemExit("Missing tuned XGBoost pipeline. Run python src/regression.py")
    saved = classification.load_model()
    if saved["name"] != "Random Forest (tuned)" or "DepositType" in saved["model"].feature_names_in_:
        raise SystemExit("Regenerate the current Random Forest with python src/tune_classification.py")
    booking = json.loads(booking_path.read_text(encoding="utf-8-sig"))
    if not isinstance(booking, dict):
        raise ValueError("Expected a JSON object containing one booking.")
    result = classification.predict_booking(booking, saved)
    features = make_input_features(pd.DataFrame([booking]), "regression")
    adr = joblib.load(reg_path).predict(features)[0]
    print(f"{result['model']}: canceled={int(result['canceled'])}, probability={result['probability']:.3f}")
    print(f"XGBoost (tuned): predicted ADR={adr:.2f}")


def compare():
    tables = [
        ("Regression | validation | selected: tuned XGBoost", "outputs/regression/validation_results.csv",
         ["Model", "MAE", "RMSE", "R2"]),
        ("Classification | selected: tuned Random Forest", "outputs/classification/model_comparison.csv",
         ["model", "version", "cv_f1", "val_f1", "test_f1", "test_roc_auc"]),
        ("Clustering", "outputs/clustering/baseline_vs_tuned.csv",
         ["algorithm", "configuration", "n_clusters", "silhouette", "davies_bouldin", "stability_ari"]),
        ("PCA / LDA | validation", "outputs/member6_milestone2/validation.csv",
         ["task", "method", "original_dimensions", "retained_dimensions", "f1", "roc_auc", "mae", "rmse", "r2"]),
    ]
    for title, path, columns in tables:
        print(f"\n{title}")
        table = pd.read_csv(ROOT / path)
        print(table[columns].round(4).to_string(index=False, na_rep=""))
    if (OUT / "test.json").exists():
        print("\nPCA / LDA experiment | selected variants on test data")
        print((OUT / "test.json").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description="City Hotel booking experiments")
    commands = parser.add_subparsers(dest="action", required=True)
    for name, help_text in [
        ("train", "Train and save five Member 6 pipelines"),
        ("evaluate", "Score the two validation-selected representations on the test split"),
        ("compare", "Compare regression, classification, clustering and PCA/LDA"),
        ("analyze", "View the team's dataset analysis"),
        ("clustering", "View baseline and optimized clustering results"),
        ("tuning", "Inspect classification and regression tuning"),
    ]:
        commands.add_parser(name, help=help_text)
    predict_parser = commands.add_parser("predict", help="Predict cancellation with Random Forest and ADR with XGBoost")
    predict_parser.add_argument("booking", type=Path, help="Booking JSON file")
    args = parser.parse_args()
    if args.action == "train":
        train()
    elif args.action == "evaluate":
        evaluate()
    elif args.action == "predict":
        try:
            predict(args.booking)
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
    elif args.action == "compare":
        compare()
    elif args.action == "tuning":
        for report in ("classification_tuning.md", "hotel_booking_regression_report.md"):
            print((ROOT / "reports" / report).read_text(encoding="utf-8"))
    else:
        pages = {"analyze": "reports/milestone2_data_validation.md",
                 "clustering": "outputs/clustering/baseline_vs_tuned.csv"}
        print((ROOT / pages[args.action]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
