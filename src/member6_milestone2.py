"""Run from the repo root: python src/member6_milestone2.py"""
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

if __package__:
    from .features import FEATURES
    from .preprocessing import build_model_pipeline, predict_booking, prepare_supervised_data
else:
    from features import FEATURES
    from preprocessing import build_model_pipeline, predict_booking, prepare_supervised_data

ROOT = Path(__file__).resolve().parents[1]


def main():
    df = pd.read_csv(ROOT / "data/H2.csv")
    out = ROOT / "outputs/member6_milestone2"
    artifacts = ROOT / "artifacts/member6_milestone2"
    out.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in ("classification", "regression"):
        split, _ = prepare_supervised_data(df, task)
        train, val = split["X_train"], split["X_val"]
        y = split["y_val"]
        variants = {"Original": None, "PCA": PCA(n_components=0.95, svd_solver="full")}
        if task == "classification":
            variants["LDA"] = LinearDiscriminantAnalysis(n_components=1)
        for name, reduction in variants.items():
            model = LogisticRegression(max_iter=2000, random_state=42) if task == "classification" else Ridge(alpha=1)
            pipe = build_model_pipeline(train, model, reduction)
            start = time.perf_counter()
            pipe.fit(train, split["y_train"])
            seconds = time.perf_counter() - start
            pred = pipe.predict(val)
            width = pipe.named_steps["preprocessor"].transform(val.iloc[:1]).shape[1]
            row = dict(task=task, method=name, train_rows=len(train), validation_rows=len(val),
                       original_dimensions=width, retained_dimensions=pipe.named_steps["model"].n_features_in_,
                       fit_seconds=round(seconds, 3))
            if name == "PCA":
                curve = np.cumsum(reduction.explained_variance_ratio_)
                row["training_variance_retained"] = curve[-1]
                fig, ax = plt.subplots()
                ax.plot(np.arange(1, len(curve) + 1), curve, marker=".")
                ax.axhline(0.95, ls="--", color="gray")
                ax.set(xlabel="Retained components", ylabel="Cumulative training variance", title=f"PCA for {task}")
                fig.tight_layout()
                fig.savefig(out / f"{task}_variance.png")
                plt.close(fig)
            if task == "classification":
                row.update(accuracy=accuracy_score(y, pred), f1=f1_score(y, pred),
                           roc_auc=roc_auc_score(y, pipe.predict_proba(val)[:, 1]))
            else:
                row.update(mae=mean_absolute_error(y, pred), rmse=np.sqrt(mean_squared_error(y, pred)),
                           r2=r2_score(y, pred))
            path = artifacts / f"{task}_{name}.joblib"
            joblib.dump(pipe, path)
            booking = df.loc[val.index[0], FEATURES[task]].to_dict()
            np.testing.assert_allclose(predict_booking(joblib.load(path), booking, task), pred[0])
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "validation.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
