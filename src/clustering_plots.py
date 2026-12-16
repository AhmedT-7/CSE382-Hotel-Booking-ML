import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA

from clustering import BASELINES, MIN_CLUSTER_SHARE, MIN_CLUSTERS, MIN_STABILITY, RANDOM_STATE

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
MUTED = "#c8c8c8"
HIGHLIGHT = "#257de0"
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#1b64be", "#efefef", "#d93a3b"])
NAMES = {"kmeans": "K-Means", "agglomerative": "Agglomerative", "gmm": "Gaussian Mixture"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})


def variant_of(params, algorithm):
    key = "n_components" if algorithm == "gmm" else "n_clusters"
    return json.dumps({k: v for k, v in json.loads(params).items() if k != key})


def variant_label(variant):
    return ", ".join(f"{k}={v}" for k, v in json.loads(variant).items())


def plot_selection(results, algorithm, path):
    results = results.copy()
    results["variant"] = [variant_of(p, algorithm) for p in results["params"]]
    selected = results[results["selected"]].iloc[0]
    extra = {"kmeans": ("inertia", "Inertia (elbow)"), "gmm": ("bic", "BIC (lower is better)"),
             "agglomerative": ("min_share", "Smallest cluster share")}[algorithm]
    panels = [("silhouette", "Silhouette (higher is better)"),
              ("davies_bouldin", "Davies-Bouldin (lower is better)"),
              ("stability_ari", "Stability ARI (eligible configs)"),
              extra]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (column, title) in zip(axes, panels):
        for variant, group in results.groupby("variant"):
            group = group.sort_values("n_clusters")
            if variant == selected["variant"]:
                continue
            ax.plot(group["n_clusters"], group[column], color=MUTED, linewidth=1, marker="o", markersize=2.5)
        best = results[results["variant"] == selected["variant"]].sort_values("n_clusters")
        ax.plot(best["n_clusters"], best[column], color=HIGHLIGHT, linewidth=2, marker="o", markersize=4)
        ax.scatter([selected["n_clusters"]], [selected[column]], s=110, facecolor="white",
                   edgecolor=HIGHLIGHT, linewidth=2, zorder=5)
        if column == "stability_ari":
            ax.axhline(MIN_STABILITY, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
        if column == "min_share":
            ax.axhline(MIN_CLUSTER_SHARE, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
        ax.axvspan(results["n_clusters"].min() - 0.5, MIN_CLUSTERS - 0.5, color="#f2f2f2", zorder=0)
        ax.text(MIN_CLUSTERS - 1, 0.02, "k<3\nexcluded", transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=7, color=TEXT_SECONDARY)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Number of clusters (k)")
        ax.set_xticks(sorted(results["n_clusters"].unique()))
        ax.set_xlim(results["n_clusters"].min() - 0.5, results["n_clusters"].max() + 0.5)
    fig.suptitle(
        f"{NAMES[algorithm]}: search results. Blue = variant of the selected configuration "
        f"({variant_label(selected['variant'])}); grey = other variants; circle = selected k={selected['n_clusters']}",
        x=0.01, ha="left", fontsize=9, color=TEXT_SECONDARY, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_dendrograms(X_eval, tuned_params, k_tuned, path):
    configs = [
        ("Baseline: ward linkage, Euclidean", "ward", "euclidean", BASELINES["agglomerative"]["n_clusters"]),
        (f"Tuned: {tuned_params['linkage']} linkage, {tuned_params['metric']}",
         tuned_params["linkage"], "euclidean" if tuned_params["linkage"] == "ward" else tuned_params["metric"], k_tuned),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    for ax, (title, method, metric, k) in zip(axes, configs):
        Z = linkage(X_eval, method=method, metric=metric)
        cut = (Z[-k, 2] + Z[-k + 1, 2]) / 2
        dendrogram(Z, ax=ax, truncate_mode="lastp", p=30, show_leaf_counts=True,
                   link_color_func=lambda _: TEXT_SECONDARY, leaf_font_size=7)
        ax.axhline(cut, color=SERIES[7], linestyle="--", linewidth=1.2)
        ax.text(ax.get_xlim()[1], cut, f"  cut at k={k}", va="bottom", ha="right", color=TEXT, fontsize=8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Merged groups (bookings per leaf in brackets)")
        ax.set_ylabel("Merge distance")
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"Agglomerative clustering dendrograms on the {len(X_eval):,}-booking evaluation sample (last 30 merges)",
                 x=0.01, ha="left", fontsize=9, color=TEXT_SECONDARY, y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def scatter_clusters(ax, points, labels, size=6, alpha=0.55, name="Cluster"):
    for cluster in np.unique(labels):
        mask = labels == cluster
        ax.scatter(points[mask, 0], points[mask, 1], s=size, alpha=alpha, color=SERIES[cluster % len(SERIES)],
                   marker=MARKERS[cluster % len(MARKERS)], linewidths=0, label=f"{name} {cluster}")


def plot_pca_grid(runs, X, eval_idx, path):
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X)
    points = pca.transform(X[eval_idx])
    variance = pca.explained_variance_ratio_
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), sharex=True, sharey=True)
    for col, (algorithm, run) in enumerate(runs.items()):
        for row, stage in enumerate(["baseline", "tuned"]):
            ax = axes[row, col]
            labels = run[stage]["labels"]
            scatter_clusters(ax, points, labels)
            r = run[stage]["row"]
            ax.set_title(f"{NAMES[algorithm]} ({stage}), k={r['n_clusters']}\n"
                         f"silhouette {r['silhouette']:.3f}, Davies-Bouldin {r['davies_bouldin']:.2f}", loc="left")
            ax.legend(loc="upper right", markerscale=2.5, fontsize=7, handletextpad=0.2)
            if row == 1:
                ax.set_xlabel(f"PC1 ({variance[0]:.0%} of variance)")
            if col == 0:
                ax.set_ylabel(f"PC2 ({variance[1]:.0%} of variance)")
    fig.suptitle("Cluster structure in two dimensions (PCA of the encoded features), evaluation sample",
                 x=0.01, ha="left", fontsize=9, color=TEXT_SECONDARY, y=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_final_pca(X, labels, algorithm, path, sample=15000):
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X)
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X), size=min(sample, len(X)), replace=False)
    points = pca.transform(X[idx])
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter_clusters(ax, points, labels[idx], size=5, alpha=0.4, name="Segment")
    centres = pca.transform(np.vstack([X[labels == c].mean(axis=0) for c in np.unique(labels)]))
    for c, (x, y) in enumerate(centres):
        ax.scatter(x, y, s=170, color=SERIES[c], marker=MARKERS[c], edgecolor=TEXT, linewidth=1.2, zorder=5)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} of variance)")
    ax.set_title(f"Final segmentation ({NAMES[algorithm]}), {len(idx):,} sampled bookings\n"
                 "Large outlined markers = segment centres. Segments overlap in 2D because PC1 and PC2 "
                 f"keep only {pca.explained_variance_ratio_[:2].sum():.0%} of the variance.", loc="left")
    ax.legend(loc="upper right", markerscale=2.5, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_profile_heatmap(df, labels, path):
    data = pd.DataFrame({
        "Lead time (days)": df["LeadTime"],
        "Week nights": df["StaysInWeekNights"],
        "Weekend nights": df["StaysInWeekendNights"],
        "Adults": df["Adults"],
        "With kids": ((df["Children"] + df["Babies"]) > 0).astype(float),
        "Repeat guest": df["IsRepeatedGuest"].astype(float),
        "Online TA": (df["MarketSegment"] == "Online TA").astype(float),
        "Offline TA/TO": (df["MarketSegment"] == "Offline TA/TO").astype(float),
        "Groups": (df["MarketSegment"] == "Groups").astype(float),
        "Corporate": (df["MarketSegment"] == "Corporate").astype(float),
        "Transient-Party": (df["CustomerType"] == "Transient-Party").astype(float),
        "Non-refundable (post hoc)": (df["DepositType"] == "Non Refund").astype(float),
        "ADR (post hoc)": df["ADR"],
        "Cancelled (post hoc)": df["IsCanceled"].astype(float),
    })
    means = data.groupby(labels).mean()
    z = (means - data.mean()) / data.std()
    shares = np.bincount(labels) / len(labels)
    fig, ax = plt.subplots(figsize=(14, 0.75 * len(means) + 1.8))
    limit = max(1.0, float(np.nanmax(np.abs(z.values))))
    ax.imshow(z.values, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    share_columns = {"With kids", "Repeat guest", "Online TA", "Offline TA/TO", "Groups", "Corporate",
                     "Transient-Party", "Non-refundable (post hoc)", "Cancelled (post hoc)"}
    for i in range(means.shape[0]):
        for j, column in enumerate(means.columns):
            value = means.iloc[i, j]
            text = f"{value:.0%}" if column in share_columns else f"{value:.1f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if abs(z.iloc[i, j]) > 0.65 * limit else TEXT)
    ax.set_xticks(range(means.shape[1]))
    ax.set_xticklabels(means.columns, rotation=30, ha="right")
    ax.set_yticks(range(means.shape[0]))
    ax.set_yticklabels([f"Segment {c} ({s:.0%})" for c, s in zip(means.index, shares)])
    ax.axvline(len(means.columns) - 3.5, color="white", linewidth=4)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Segment profiles: cell = segment mean; colour = difference from the all-bookings mean "
                 "(blue below, red above). Post-hoc columns were not used to form segments.", loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_all_plots(runs, X, eval_idx, df, final_labels, final_algorithm, output_dir):
    for algorithm, run in runs.items():
        plot_selection(run["results"], algorithm, output_dir / f"{algorithm}_selection.png")
    plot_dendrograms(X[eval_idx], runs["agglomerative"]["tuned"]["params"],
                     runs["agglomerative"]["tuned"]["row"]["n_clusters"], output_dir / "agglomerative_dendrograms.png")
    plot_pca_grid(runs, X, eval_idx, output_dir / "pca_baseline_vs_tuned.png")
    plot_final_pca(X, final_labels, final_algorithm, output_dir / "final_segments_pca.png")
    plot_profile_heatmap(df, final_labels, output_dir / "final_segment_profiles.png")
