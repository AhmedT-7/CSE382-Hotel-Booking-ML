"""Compare baseline and tuned cancellation models, test them, save the best.

python src/tune_classification.py   (several minutes)

Tables and figures go to outputs/classification/.
The selected model goes to artifacts/classification_model.joblib.
"""

import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedGroupKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

# Works both as `python src/tune_classification.py` and as a package import.
try:
    from .classification import (
        MODEL_PATH,
        PROJECT_DIR,
        baseline_models,
        get_scores,
        load_splits,
        training_data,
    )
    from .preprocessing import build_preprocessor
except ImportError:
    from classification import (
        MODEL_PATH,
        PROJECT_DIR,
        baseline_models,
        get_scores,
        load_splits,
        training_data,
    )
    from preprocessing import build_preprocessor


OUTPUT_DIR = PROJECT_DIR / "outputs" / "classification"


def tuning_settings():
    return {
        "Logistic Regression": {
            "classifier": LogisticRegression(max_iter=1000, random_state=42),
            "parameters": {
                "classifier__C": [0.1, 1.0, 10.0],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "Random Forest": {
            "classifier": RandomForestClassifier(random_state=42, n_jobs=-1),
            "parameters": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [None, 20],
                "classifier__min_samples_leaf": [1, 5],
                "classifier__class_weight": [None, "balanced_subsample"],
            },
        },
        "RBF SVM": {
            "classifier": CalibratedClassifierCV(
                estimator=SVC(kernel="rbf", random_state=42),
                cv=3,
                ensemble=False,
            ),
            "parameters": {
                "classifier__estimator__C": [0.1, 1.0, 10.0],
                "classifier__estimator__gamma": ["scale", "auto"],
                "classifier__estimator__class_weight": [None, "balanced"],
            },
        },
    }


def metrics(model, X, y, prefix):
    predicted = model.predict(X)
    scores = get_scores(model, X)
    tn, fp, fn, tp = confusion_matrix(y, predicted).ravel()

    values = {
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted),
        "recall": recall_score(y, predicted),
        "f1": f1_score(y, predicted),
        "roc_auc": roc_auc_score(y, scores),
        "pr_auc": average_precision_score(y, scores),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
    return {f"{prefix}_{key}": value for key, value in values.items()}


def train_all(splits, preprocessor):
    """Train the baseline and tuned version of every model."""
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    baselines = baseline_models()
    rows, models = [], []

    for name, settings in tuning_settings().items():
        X_train, y_train = training_data(name, splits)
        # Rows with identical inputs stay in the same fold.
        groups = pd.util.hash_pandas_object(
            X_train.reset_index(drop=True), index=False
        )

        print(f"\n===== {name} ({len(y_train)} training rows) =====")

        baseline = Pipeline(steps=[
            ("preprocessing", clone(preprocessor)),
            ("classifier", baselines[name]),
        ])
        cv_f1 = cross_val_score(
            baseline, X_train, y_train, groups=groups, cv=cv, scoring="f1"
        ).mean()
        start = time.perf_counter()
        baseline.fit(X_train, y_train)
        rows.append({
            "model": name,
            "version": "baseline",
            "settings": "defaults",
            "cv_f1": cv_f1,
            "train_seconds": time.perf_counter() - start,
        })
        models.append(baseline)

        search = RandomizedSearchCV(
            estimator=Pipeline(steps=[
                ("preprocessing", clone(preprocessor)),
                ("classifier", settings["classifier"]),
            ]),
            param_distributions=settings["parameters"],
            n_iter=6,
            scoring="f1",
            cv=cv,
            random_state=42,
        )
        search.fit(X_train, y_train, groups=groups)
        best = {
            key.split("__")[-1]: value
            for key, value in search.best_params_.items()
        }
        rows.append({
            "model": name,
            "version": "tuned",
            "settings": str(best),
            "cv_f1": search.best_score_,
            "train_seconds": search.refit_time_,
        })
        models.append(search.best_estimator_)
        print("Best settings:", best)

    for row, model in zip(rows, models):
        row.update(metrics(model, splits["X_val"], splits["y_val"], "val"))

    return rows, models


def deposit_type_check(model, name, splits):
    """Validation scores of the selected model with and without DepositType."""
    X_train, y_train = training_data(name, splits)
    X_train = X_train.drop(columns="DepositType")

    reduced = Pipeline(steps=[
        ("preprocessing", build_preprocessor(X_train)),
        ("classifier", clone(model.named_steps["classifier"])),
    ])
    reduced.fit(X_train, y_train)

    results = []
    for label, fitted, X_val in [
        ("with DepositType", model, splits["X_val"]),
        ("without DepositType", reduced,
         splits["X_val"].drop(columns="DepositType")),
    ]:
        values = metrics(fitted, X_val, splits["y_val"], "val")
        results.append({"inputs": label, **values})

    return pd.DataFrame(results)


def save_figures(table, models, splits):
    X_test, y_test = splits["X_test"], splits["y_test"]
    labels = table["model"] + " (" + table["version"] + ")"

    fig, ax = plt.subplots(figsize=(8, 6))
    for label, model in zip(labels, models):
        false_rate, true_rate, _ = roc_curve(y_test, get_scores(model, X_test))
        ax.plot(false_rate, true_rate, label=label)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the test set")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)

    # Columns: the three models. Rows: baseline, tuned.
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for index, (label, row) in enumerate(zip(labels, table.itertuples())):
        ax = axes[index % 2][index // 2]
        matrix = [[row.test_tn, row.test_fp], [row.test_fn, row.test_tp]]
        ax.imshow(matrix, cmap="Blues")
        for i in range(2):
            for j in range(2):
                dark = matrix[i][j] > max(map(max, matrix)) / 2
                ax.text(j, i, matrix[i][j], ha="center", va="center",
                        color="white" if dark else "black")
        ax.set_xticks([0, 1], ["Not canceled", "Canceled"])
        ax.set_yticks([0, 1], ["Not canceled", "Canceled"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(label, fontsize=10)
    fig.suptitle("Confusion matrices on the test set")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def save_feature_importance(model, splits):
    """How much validation F1 drops when one input is shuffled."""
    result = permutation_importance(
        model, splits["X_val"], splits["y_val"],
        scoring="f1", n_repeats=3, random_state=42,
    )
    table = pd.DataFrame({
        "feature": splits["X_val"].columns,
        "f1_drop": result.importances_mean,
        "f1_drop_std": result.importances_std,
    }).sort_values("f1_drop", ascending=False)
    table.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    top = table.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["feature"], top["f1_drop"], xerr=top["f1_drop_std"])
    ax.set_xlabel("Drop in validation F1 when the input is shuffled")
    ax.set_title("Most important inputs (selected model)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)
    return table


def main():
    splits, preprocessor = load_splits()
    rows, models = train_all(splits, preprocessor)

    # Model selection uses validation F1 only, before the test set is touched.
    best = max(range(len(rows)), key=lambda i: rows[i]["val_f1"])
    best_name = rows[best]["model"]
    best_version = rows[best]["version"]

    for row, model in zip(rows, models):
        row.update(metrics(model, splits["X_test"], splits["y_test"], "test"))
    table = pd.DataFrame(rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    check = deposit_type_check(models[best], best_name, splits)
    check.to_csv(OUTPUT_DIR / "deposit_type_check.csv", index=False)

    save_figures(table, models, splits)
    importance = save_feature_importance(models[best], splits)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(
        {"model": models[best], "name": f"{best_name} ({best_version})"},
        MODEL_PATH,
        compress=3,
    )

    shown = ["model", "version", "cv_f1", "train_seconds"]
    for prefix in ["val", "test"]:
        columns = [
            f"{prefix}_{key}"
            for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
        ]
        print(f"\n===== {prefix} results =====")
        print(table[shown[:2] + columns].round(4).to_string(index=False))

    print("\n===== cross-validation and training time =====")
    print(table[shown].round(4).to_string(index=False))

    print("\n===== DepositType check (validation) =====")
    print(check[["inputs", "val_f1", "val_recall", "val_roc_auc"]]
          .round(4).to_string(index=False))

    print("\n===== most important inputs (validation F1 drop) =====")
    print(importance.head(8).round(4).to_string(index=False))

    print(f"\nSelected by validation F1: {best_name} ({best_version})")
    print("Saved model:", MODEL_PATH)


if __name__ == "__main__":
    main()
