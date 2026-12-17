from pathlib import Path
import pandas as pd
import numpy as np
import warnings
import joblib
import time

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from cleaning import clean_data
from preprocessing import prepare_supervised_data

warnings.filterwarnings("ignore", message="X does not have valid feature names")

def evaluate_model(model, X_train, y_train, X_val, y_val, X_test, y_test):
    start = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - start
    y_pred = model.predict(X_val)
    mae = mean_absolute_error(y_val, y_pred)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    r2 = r2_score(y_val, y_pred)
    
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "Elapsed_s": elapsed}, model


def main():
    project_dir = Path(__file__).resolve().parent.parent
    dataset_path = project_dir / "data" / "H2.csv"
    
    print("Loading and cleaning dataset for Regression task...")
    df = pd.read_csv(dataset_path)
    df = clean_data(df)
    
    print("Preparing features and supervised splits...")
    splits, preprocessor = prepare_supervised_data(df, "regression")
    for part in ["train", "val", "test"]:
        keep = splits[f"y_{part}"] < 1000
        splits[f"X_{part}"] = splits[f"X_{part}"][keep]
        splits[f"y_{part}"] = splits[f"y_{part}"][keep]
        if part == "train":
            splits["groups_train"] = np.asarray(splits["groups_train"])[keep.to_numpy()]

    X_train = splits["X_train"]
    X_val = splits["X_val"]
    X_test = splits["X_test"]
    
    y_train = splits["y_train"]
    y_val = splits["y_val"]
    y_test = splits["y_test"]
    groups_train = splits["groups_train"]
    results = []
    
    models = {
        "Linear Regression": {
            "model": LinearRegression(),
            "params": {} 
        },
        "Decision Tree": {
            "model": DecisionTreeRegressor(random_state=42),
            "params": {
                "max_depth": [5, 10, 20, None],
                "min_samples_split": [2, 10, 20]
            }
        },
        "Random Forest": {
            "model": RandomForestRegressor(random_state=42, n_jobs=-1, min_samples_leaf=5),
            "params": {
                "n_estimators": [100, 300],
                "max_depth": [None, 20],
                "min_samples_leaf": [1, 5]
            }
        },
        "XGBoost": {
            "model": XGBRegressor(random_state=42, n_jobs=-1, tree_method="hist"),
            "params": {
                "n_estimators": [300, 600],
                "learning_rate": [0.05, 0.1],
                "max_depth": [6, 10]
            }
        },
        "LightGBM": {
            "model": LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1),
            "params": {
                "n_estimators": [300, 600],
                "learning_rate": [0.05, 0.1],
                "num_leaves": [31, 63]
            }
        }
    }
    
    artifacts_dir = project_dir / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)
    
    for name, config in models.items():
        print(f"\n---------------------------------------------")
        print(f"Evaluating: {name}")
        print(f"---------------------------------------------")

        pipe = Pipeline([
            ("prep", clone(preprocessor)),
            ("model", clone(config["model"])),
        ])
        
        metrics_base, fitted_base = evaluate_model(
            pipe, X_train, y_train, X_val, y_val, X_test, y_test
        )
        joblib.dump(fitted_base, artifacts_dir / f"reg_{name.lower().replace(' ', '_')}_baseline.pkl")
        results.append({
            "Model": f"{name} (Baseline)",
            **metrics_base
        })
        print(f"-> Baseline | MAE: {metrics_base['MAE']:.4f} | RMSE: {metrics_base['RMSE']:.4f} | R2: {metrics_base['R2']:.4f} | Elapsed Time: {metrics_base['Elapsed_s']:.4f}")
        
        if config["params"]:
            grid_search = GridSearchCV(
                estimator=pipe,
                param_grid={f"model__{k}": v for k, v in config["params"].items()},
                scoring="neg_root_mean_squared_error",
                cv=GroupKFold(n_splits=3),
                n_jobs=1
            )
            start = time.perf_counter()
            grid_search.fit(X_train, y_train, groups=groups_train)
            tuned_elapsed = time.perf_counter() - start
            best_model = grid_search.best_estimator_
            
            metrics_tuned, _ = evaluate_model(
                best_model, X_train, y_train, X_val, y_val, X_test, y_test
            )
            metrics_tuned['Elapsed_s'] = tuned_elapsed
            results.append({
                "Model": f"{name} (Tuned)",
                **metrics_tuned
            })
            print(f"-> Tuned Best Params: {grid_search.best_params_}")
            print(f"-> Tuned    | MAE: {metrics_tuned['MAE']:.4f} | RMSE: {metrics_tuned['RMSE']:.4f} | R2: {metrics_tuned['R2']:.4f} | Elapsed Time: {tuned_elapsed:.4f}")
            
            filename = f"reg_{name.lower().replace(' ', '_')}_tuned.pkl"
            joblib.dump(best_model, artifacts_dir / filename)
        else:
            filename = f"reg_{name.lower().replace(' ', '_')}_baseline.pkl"
            joblib.dump(fitted_base, artifacts_dir / filename)

    results_df = pd.DataFrame(results)
    print("\n========================================================")
    print("FINAL REGRESSION MODEL COMPARISON RESULTS")
    print("========================================================")
    print(results_df.to_string(index=False))
    
    print("\n[SUCCESS] Model artifacts successfully saved to /artifacts/")


if __name__ == "__main__":
    main()