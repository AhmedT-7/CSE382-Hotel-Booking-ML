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


def main():
    parser = argparse.ArgumentParser(description="City Hotel booking experiments")
    commands = parser.add_subparsers(dest="action", required=True)
    for name, help_text in [
        ("train", "Train and save five Member 6 pipelines"),
        ("evaluate", "Score the two validation-selected representations on the test split"),
        ("compare", "View Member 6 validation and final test results"),
        ("analyze", "View the team's dataset analysis"),
        ("clustering", "View baseline and optimized clustering results"),
        ("tuning", "Inspect the team's classification tuning report"),
    ]:
        commands.add_parser(name, help=help_text)
    predict = commands.add_parser("predict", help="Use the selected Member 6 pipelines")
    predict.add_argument("booking", type=Path, help="Booking JSON file")
    args = parser.parse_args()
    if args.action == "train":
        train()
    elif args.action == "evaluate":
        evaluate()
    elif args.action == "predict":
        booking = json.loads(args.booking.read_text(encoding="utf-8-sig"))
        for task, method in winners().items():
            pipe = load(task, method)
            X = make_input_features(pd.DataFrame([booking]), task)
            if task == "classification":
                print(f"Logistic regression ({method}): canceled={pipe.predict(X)[0]}, probability={pipe.predict_proba(X)[0, 1]:.3f}")
            else:
                print(f"Ridge ({method}): predicted ADR={pipe.predict(X)[0]:.2f}")
    elif args.action == "compare":
        print(pd.read_csv(OUT / "validation.csv").round(4).to_string(index=False, na_rep=""))
        if (OUT / "test.json").exists():
            print((OUT / "test.json").read_text(encoding="utf-8"))
    else:
        pages = {"analyze": "reports/milestone2_data_validation.md",
                 "clustering": "outputs/clustering/baseline_vs_tuned.csv",
                 "tuning": "reports/classification_tuning.md"}
        print((ROOT / pages[args.action]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
