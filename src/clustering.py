import argparse
import json
import time
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from cleaning import clean_data

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "H2.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "clustering"
ARTIFACT_DIR = PROJECT_DIR / "artifacts" / "clustering"
SEGMENTER_PATH = ARTIFACT_DIR / "final_segmenter.joblib"

RANDOM_STATE = 42
EVAL_SAMPLE_SIZE = 5000
STABILITY_REPEATS = 10
STABILITY_SUBSAMPLE = 0.5
MIN_CLUSTERS = 3
MIN_CLUSTER_SHARE = 0.05
MIN_STABILITY = 0.90
ALGORITHMS = ["kmeans", "agglomerative", "gmm"]

NUMERIC_FEATURES = ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults"]
FLAG_FEATURES = ["IsRepeatedGuest", "HasKids", "HasPreviousCancellation", "HasPreviousBooking"]
CATEGORICAL_FEATURES = ["MarketSegment", "DistributionChannel", "CustomerType", "Meal"]
INPUT_FEATURES = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    *CATEGORICAL_FEATURES,
]

EXCLUDED_FEATURES = {
    "IsCanceled": "final outcome of the booking; used only to describe clusters after fitting",
    "ReservationStatus": "final outcome of the booking",
    "ReservationStatusDate": "recorded after the outcome",
    "ADR": "regression target and settled price; used only to describe clusters after fitting",
    "AssignedRoomType": "known only at check-in",
    "BookingChanges": "accumulates after the booking is made",
    "DaysInWaitingList": "accumulates after the booking is made",
    "TotalOfSpecialRequests": "can change after the booking is made",
    "RequiredCarParkingSpaces": "can change after the booking is made",
    "Country": "often confirmed at check-in; 166 levels would dominate distances",
    "Agent": "anonymised ID with over 200 levels",
    "Company": "anonymised ID, about 95% missing",
    "ArrivalDateYear": "calendar position, not booking behaviour",
    "ArrivalDateMonth": "calendar position, not booking behaviour",
    "ArrivalDateWeekNumber": "calendar position, not booking behaviour",
    "ArrivalDateDayOfMonth": "calendar position, not booking behaviour",
    "ReservedRoomType": "anonymised room codes that cannot be interpreted",
    "DepositType": "calculated from payments recorded up to arrival or cancellation, not known at booking",
}

BASELINES = {
    "kmeans": {"n_clusters": 4},
    "agglomerative": {"n_clusters": 4},
    "gmm": {"n_components": 4},
}

K_VALUES = list(range(2, 11))


def search_space(algorithm):
    if algorithm == "kmeans":
        return [
            {"n_clusters": k, "init": init, "n_init": n_init}
            for k, init, n_init in product(K_VALUES, ["k-means++", "random"], [1, 10])
        ]
    if algorithm == "agglomerative":
        options = [("ward", "euclidean")] + list(
            product(["average", "complete", "single"], ["euclidean", "manhattan", "cosine"])
        )
        return [
            {"n_clusters": k, "linkage": linkage, "metric": metric}
            for k, (linkage, metric) in product(K_VALUES, options)
        ]
    if algorithm == "gmm":
        return [
            {"n_components": k, "covariance_type": covariance}
            for k, covariance in product(K_VALUES, ["full", "tied", "diag", "spherical"])
        ]
    raise ValueError(f"Unknown algorithm: {algorithm}")


def describe_search_space(algorithm):
    if algorithm == "kmeans":
        return {"n_clusters": K_VALUES, "init": ["k-means++", "random"], "n_init": [1, 10]}
    if algorithm == "agglomerative":
        return {
            "n_clusters": K_VALUES,
            "linkage/metric": ["ward/euclidean"]
            + [f"{l}/{m}" for l, m in product(["average", "complete", "single"], ["euclidean", "manhattan", "cosine"])],
        }
    return {"n_components": K_VALUES, "covariance_type": ["full", "tied", "diag", "spherical"]}


def load_data(path=DATA_PATH):
    return clean_data(pd.read_csv(path), remove_zero_guests=True).reset_index(drop=True)


def derive_features(df, categorical=None):
    categorical = categorical or CATEGORICAL_FEATURES
    out = df[NUMERIC_FEATURES + categorical].copy()
    out["IsRepeatedGuest"] = df["IsRepeatedGuest"].astype(int)
    out["HasKids"] = ((df["Children"].fillna(0) + df["Babies"]) > 0).astype(int)
    out["HasPreviousCancellation"] = (df["PreviousCancellations"] > 0).astype(int)
    out["HasPreviousBooking"] = (df["PreviousBookingsNotCanceled"] > 0).astype(int)
    return out[NUMERIC_FEATURES + FLAG_FEATURES + categorical]


def build_preprocessor(categorical=None):
    categorical = categorical or CATEGORICAL_FEATURES
    numeric = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    encoder = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("flags", "passthrough", FLAG_FEATURES),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    return Pipeline([
        ("derive", FunctionTransformer(derive_features, kw_args={"categorical": categorical})),
        ("encode", encoder),
    ])


def make_model(algorithm, params, seed=RANDOM_STATE):
    if algorithm == "kmeans":
        return KMeans(random_state=seed, **params)
    if algorithm == "agglomerative":
        return AgglomerativeClustering(**params)
    if algorithm == "gmm":
        return GaussianMixture(random_state=seed, **params)
    raise ValueError(f"Unknown algorithm: {algorithm}")


def agglomerative_metric(params):
    return "euclidean" if params.get("linkage", "ward") == "ward" else params["metric"]


def n_clusters_of(params):
    return params.get("n_clusters", params.get("n_components"))


def relabel_by_size(labels):
    order = np.argsort(-np.bincount(labels), kind="stable")
    mapping = np.empty_like(order)
    mapping[order] = np.arange(len(order))
    return mapping[labels]


def fit_labels(algorithm, params, X, eval_idx, seed=RANDOM_STATE):
    start = time.perf_counter()
    if algorithm == "agglomerative":
        labels = relabel_by_size(make_model(algorithm, params).fit_predict(X[eval_idx]))
        return labels, labels, time.perf_counter() - start, {}
    model = make_model(algorithm, params, seed).fit(X)
    fit_time = time.perf_counter() - start
    full = relabel_by_size(model.predict(X))
    extra = {"inertia": float(model.inertia_)} if algorithm == "kmeans" else {"bic": float(model.bic(X))}
    return full[eval_idx], full, fit_time, extra


def internal_metrics(X_eval, labels_eval, labels_share):
    shares = np.bincount(labels_share) / len(labels_share)
    found = int((shares > 0).sum())
    if len(np.unique(labels_eval)) < 2:
        return {"clusters_found": found, "silhouette": np.nan, "davies_bouldin": np.nan,
                "calinski_harabasz": np.nan, "min_share": float(shares.min()), "max_share": float(shares.max())}
    return {
        "clusters_found": found,
        "silhouette": float(silhouette_score(X_eval, labels_eval)),
        "davies_bouldin": float(davies_bouldin_score(X_eval, labels_eval)),
        "calinski_harabasz": float(calinski_harabasz_score(X_eval, labels_eval)),
        "min_share": float(shares[shares > 0].min()),
        "max_share": float(shares.max()),
    }


def stability(algorithm, params, X, eval_idx, reference):
    scores = []
    for repeat in range(1, STABILITY_REPEATS + 1):
        rng = np.random.default_rng(RANDOM_STATE + repeat)
        if algorithm == "agglomerative":
            fit_idx = rng.choice(len(X), size=len(eval_idx), replace=False)
            fit_labels_ = make_model(algorithm, params).fit_predict(X[fit_idx])
            knn = KNeighborsClassifier(n_neighbors=1, metric=agglomerative_metric(params)).fit(X[fit_idx], fit_labels_)
            predicted = knn.predict(X[eval_idx])
        else:
            fit_idx = rng.choice(len(X), size=int(len(X) * STABILITY_SUBSAMPLE), replace=False)
            model = make_model(algorithm, params, seed=RANDOM_STATE + repeat).fit(X[fit_idx])
            predicted = model.predict(X[eval_idx])
        scores.append(adjusted_rand_score(reference, predicted))
    return float(np.mean(scores))


def is_eligible(row):
    return (
        row["n_clusters"] >= MIN_CLUSTERS
        and row["clusters_found"] == row["n_clusters"]
        and row["min_share"] >= MIN_CLUSTER_SHARE
    )


def evaluate_config(algorithm, params, X, eval_idx, with_stability):
    labels_eval, labels_full, fit_time, extra = fit_labels(algorithm, params, X, eval_idx)
    row = {
        "algorithm": algorithm,
        "params": json.dumps(params),
        "n_clusters": n_clusters_of(params),
        **params,
        **internal_metrics(X[eval_idx], labels_eval, labels_full),
        **extra,
        "fit_time_sec": round(fit_time, 3),
    }
    row["eligible"] = bool(is_eligible(row))
    row["stability_ari"] = (
        stability(algorithm, params, X, eval_idx, labels_eval) if with_stability or row["eligible"] else np.nan
    )
    return row, labels_eval, labels_full


def select_best(results):
    candidates = results[results["eligible"] & (results["stability_ari"] >= MIN_STABILITY)]
    if candidates.empty:
        candidates = results[results["eligible"]].sort_values("stability_ari", ascending=False).head(1)
    best = candidates.sort_values(["silhouette", "n_clusters"], ascending=[False, True]).iloc[0]
    results["selected"] = results["params"] == best["params"]
    return json.loads(best["params"])


def tune(algorithm, X, eval_idx):
    rows = []
    for params in search_space(algorithm):
        row, _, _ = evaluate_config(algorithm, params, X, eval_idx, with_stability=False)
        rows.append(row)
        print(f"  {algorithm:<13} {row['params']:<70} sil={row['silhouette']:.3f} "
              f"db={row['davies_bouldin']:.2f} min={row['min_share']:.3f} "
              f"ari={row['stability_ari']:.3f}", flush=True)
    results = pd.DataFrame(rows)
    best = select_best(results)
    return results, best


def run_algorithm(algorithm, X, eval_idx):
    print(f"\n[{algorithm}] baseline {BASELINES[algorithm]}")
    baseline_row, baseline_labels, _ = evaluate_config(algorithm, BASELINES[algorithm], X, eval_idx, with_stability=True)
    print(f"[{algorithm}] searching {len(search_space(algorithm))} configurations")
    results, best = tune(algorithm, X, eval_idx)
    tuned_row, tuned_labels, _ = evaluate_config(algorithm, best, X, eval_idx, with_stability=True)
    results.to_csv(OUTPUT_DIR / f"{algorithm}_search.csv", index=False)
    print(f"[{algorithm}] best {best}")
    return {
        "results": results,
        "baseline": {"row": baseline_row, "labels": baseline_labels},
        "tuned": {"row": tuned_row, "labels": tuned_labels, "params": best},
    }


def comparison_table(runs):
    rows = []
    for algorithm, run in runs.items():
        for stage in ["baseline", "tuned"]:
            row = run[stage]["row"]
            rows.append({
                "algorithm": algorithm,
                "configuration": stage,
                "params": row["params"],
                "n_clusters": row["n_clusters"],
                "silhouette": round(row["silhouette"], 4),
                "davies_bouldin": round(row["davies_bouldin"], 4),
                "calinski_harabasz": round(row["calinski_harabasz"], 1),
                "min_share": round(row["min_share"], 4),
                "max_share": round(row["max_share"], 4),
                "stability_ari": round(row["stability_ari"], 4),
                "fit_time_sec": row["fit_time_sec"],
            })
    return pd.DataFrame(rows)


def choose_final(comparison):
    tuned = comparison[comparison["configuration"] == "tuned"]
    return tuned.sort_values("silhouette", ascending=False).iloc[0]["algorithm"]


def build_segmenter(algorithm, params, df):
    preprocessor = build_preprocessor()
    X = preprocessor.fit_transform(df[INPUT_FEATURES])
    if algorithm == "agglomerative":
        rng = np.random.default_rng(RANDOM_STATE)
        idx = rng.choice(len(X), size=EVAL_SAMPLE_SIZE, replace=False)
        labels = relabel_by_size(make_model(algorithm, params).fit_predict(X[idx]))
        model = KNeighborsClassifier(n_neighbors=1, metric=agglomerative_metric(params)).fit(X[idx], labels)
    else:
        model = make_model(algorithm, params).fit(X)
    segmenter = Pipeline([("preprocess", preprocessor), ("model", model)])
    raw = segmenter.predict(df[INPUT_FEATURES])
    order = np.argsort(-np.bincount(raw), kind="stable")
    mapping = np.empty_like(order)
    mapping[order] = np.arange(len(order))
    return segmenter, mapping, mapping[raw]


def profile_segments(df, labels):
    data = df.assign(
        Segment=labels,
        HasKids=((df["Children"] + df["Babies"]) > 0).astype(int),
        TotalNights=df["StaysInWeekendNights"] + df["StaysInWeekNights"],
        NonRefundable=(df["DepositType"] == "Non Refund").astype(int),
        OnlineTA=(df["MarketSegment"] == "Online TA").astype(int),
        Groups=(df["MarketSegment"] == "Groups").astype(int),
        Corporate=(df["MarketSegment"] == "Corporate").astype(int),
        TransientParty=(df["CustomerType"] == "Transient-Party").astype(int),
    )
    profile = data.groupby("Segment").agg(
        Bookings=("LeadTime", "size"),
        MedianLeadTime=("LeadTime", "median"),
        MeanWeekNights=("StaysInWeekNights", "mean"),
        MeanWeekendNights=("StaysInWeekendNights", "mean"),
        MeanAdults=("Adults", "mean"),
        ShareWithKids=("HasKids", "mean"),
        ShareRepeatedGuest=("IsRepeatedGuest", "mean"),
        ShareOnlineTA=("OnlineTA", "mean"),
        ShareGroups=("Groups", "mean"),
        ShareCorporate=("Corporate", "mean"),
        ShareTransientParty=("TransientParty", "mean"),
        ShareNonRefundable=("NonRefundable", "mean"),
        TopMarketSegment=("MarketSegment", lambda s: s.mode().iloc[0]),
        TopCustomerType=("CustomerType", lambda s: s.mode().iloc[0]),
        MedianADR_posthoc=("ADR", "median"),
        CancelRate_posthoc=("IsCanceled", "mean"),
    )
    profile.insert(1, "Share", profile["Bookings"] / profile["Bookings"].sum())
    return profile.round(3)


def load_segmenter(path=SEGMENTER_PATH):
    return joblib.load(path)


def assign_segments(bookings, bundle=None):
    bundle = bundle or load_segmenter()
    raw = bundle["segmenter"].predict(bookings[INPUT_FEATURES])
    return np.asarray(bundle["label_mapping"])[raw]


def deposit_type_check(df, algorithm, params):
    rows, reference = [], None
    variants = [("without DepositType (used)", CATEGORICAL_FEATURES),
                ("with DepositType", CATEGORICAL_FEATURES + ["DepositType"])]
    for name, categorical in variants:
        X = build_preprocessor(categorical).fit_transform(df)
        eval_idx = np.random.default_rng(RANDOM_STATE).choice(len(X), size=EVAL_SAMPLE_SIZE, replace=False)
        labels_eval, labels_full, _, _ = fit_labels(algorithm, params, X, eval_idx)
        described = df if len(labels_full) == len(df) else df.iloc[eval_idx]
        cancel = described["IsCanceled"].groupby(labels_full).mean()
        reference = labels_eval if reference is None else reference
        rows.append({
            "inputs": name,
            "silhouette": round(float(silhouette_score(X[eval_idx], labels_eval)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(X[eval_idx], labels_eval)), 4),
            "stability_ari": round(stability(algorithm, params, X, eval_idx, labels_eval), 4),
            "agreement_with_final_ari": round(float(adjusted_rand_score(reference, labels_eval)), 4),
            "lowest_segment_cancel_rate": round(float(cancel.min()), 4),
            "highest_segment_cancel_rate": round(float(cancel.max()), 4),
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DIR / "deposit_type_check.csv", index=False)
    print("\nDepositType check (cancellation used only to describe segments)")
    print(table.to_string(index=False))
    return table


def run_deposit_check():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if SEGMENTER_PATH.exists():
        bundle = load_segmenter()
        algorithm, params = bundle["algorithm"], bundle["params"]
    else:
        algorithm, params = "kmeans", {"n_clusters": 8, "init": "k-means++", "n_init": 10}
    deposit_type_check(load_data(), algorithm, params)


def run(algorithms=ALGORITHMS, make_plots=True):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    X = build_preprocessor().fit_transform(df[INPUT_FEATURES])
    eval_idx = np.random.default_rng(RANDOM_STATE).choice(len(X), size=EVAL_SAMPLE_SIZE, replace=False)
    print(f"Bookings: {len(df)}  Encoded features: {X.shape[1]}  Evaluation sample: {EVAL_SAMPLE_SIZE}")

    runs = {algorithm: run_algorithm(algorithm, X, eval_idx) for algorithm in algorithms}
    comparison = comparison_table(runs)
    comparison.to_csv(OUTPUT_DIR / "baseline_vs_tuned.csv", index=False)

    summary = {
        "protocol": {
            "bookings": len(df),
            "encoded_features": int(X.shape[1]),
            "evaluation_sample_size": EVAL_SAMPLE_SIZE,
            "random_state": RANDOM_STATE,
            "selection_metric": "silhouette (maximise)",
            "constraints": {
                "min_clusters": MIN_CLUSTERS,
                "min_cluster_share": MIN_CLUSTER_SHARE,
                "min_stability_ari": MIN_STABILITY,
            },
            "stability": f"mean ARI over {STABILITY_REPEATS} refits on resampled data",
        },
        "input_features": INPUT_FEATURES,
        "model_features": NUMERIC_FEATURES + FLAG_FEATURES + CATEGORICAL_FEATURES,
        "excluded_features": EXCLUDED_FEATURES,
        "baselines": BASELINES,
        "search_spaces": {a: describe_search_space(a) for a in algorithms},
        "best_configurations": {a: runs[a]["tuned"]["params"] for a in algorithms},
    }

    print("\nBaseline vs tuned (evaluation sample)")
    print(comparison.drop(columns="params").to_string(index=False))

    if set(algorithms) == set(ALGORITHMS):
        final_algorithm = choose_final(comparison)
        final_params = runs[final_algorithm]["tuned"]["params"]
        segmenter, mapping, labels = build_segmenter(final_algorithm, final_params, df)
        profile = profile_segments(df, labels)
        profile.to_csv(OUTPUT_DIR / "final_segment_profile.csv")
        joblib.dump(
            {"algorithm": final_algorithm, "params": final_params, "segmenter": segmenter,
             "label_mapping": mapping.tolist(), "profile": profile},
            SEGMENTER_PATH,
        )
        full_metrics = {
            "silhouette_20k_sample": float(silhouette_score(X, labels, sample_size=20000, random_state=RANDOM_STATE)),
            "davies_bouldin_full": float(davies_bouldin_score(X, labels)),
            "calinski_harabasz_full": float(calinski_harabasz_score(X, labels)),
        }
        summary["final_model"] = {"algorithm": final_algorithm, "params": final_params,
                                  "full_data_metrics": full_metrics}
        print(f"\nFinal segmentation: {final_algorithm} {final_params}")
        print(f"Full-data metrics: {json.dumps({k: round(v, 4) for k, v in full_metrics.items()})}")
        print(profile.to_string())
        summary["deposit_type_check"] = deposit_type_check(df, final_algorithm, final_params).to_dict("records")
        if make_plots:
            from clustering_plots import make_all_plots
            make_all_plots(runs, X, eval_idx, df, labels, final_algorithm, OUTPUT_DIR)

    (OUTPUT_DIR / "clustering_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nOutputs written to {OUTPUT_DIR}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Booking segmentation: baseline and tuned clustering")
    parser.add_argument("--algorithm", choices=ALGORITHMS + ["all"], default="all")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--deposit-check", action="store_true", help="only rerun the DepositType check")
    args = parser.parse_args()
    if args.deposit_check:
        run_deposit_check()
        return
    algorithms = ALGORITHMS if args.algorithm == "all" else [args.algorithm]
    run(algorithms, make_plots=not args.no_plots)


if __name__ == "__main__":
    import clustering

    clustering.main()
