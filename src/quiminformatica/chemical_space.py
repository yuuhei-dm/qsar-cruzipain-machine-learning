"""PCA e agrupamento exploratório nas oito variáveis DESC8."""

import json
import logging
import platform
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from quiminformatica.audit import sha256
from quiminformatica.descriptors import DESCRIPTORS

FEATURES = DESCRIPTORS[:-1]  # MolWt é uma coluna auxiliar da etapa de Lipinski.
SEEDS = (42, 7, 19, 31, 73)
N_INIT = 30
SELECTED_K = 2
TABLES = Path("results/tables")
PROPERTIES = TABLES / "descriptor_properties.csv"
ACTIVITY = TABLES / "descriptor_supervised.csv"
SCAFFOLDS = TABLES / "selection_bias_structures.csv"


def fit_pca(properties: pd.DataFrame):
    values = properties.loc[:, FEATURES]
    if not np.isfinite(values.to_numpy()).all() or values.nunique().le(1).any():
        raise ValueError("Os descritores devem ser finitos e ter variância diferente de zero.")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(values)
    pca = PCA(svd_solver="full")
    scores = pca.fit_transform(scaled)
    components = [f"PC{i}" for i in range(1, len(FEATURES) + 1)]
    variance = pd.DataFrame(
        {
            "component": components,
            "eigenvalue": pca.explained_variance_,
            "explained_ratio": pca.explained_variance_ratio_,
            "cumulative_ratio": pca.explained_variance_ratio_.cumsum(),
        }
    )
    weights = pd.DataFrame(pca.components_.T, index=FEATURES, columns=components)
    weights.index.name = "descriptor"
    # Correlação empírica entre cada variável padronizada e cada score.
    loadings = pd.DataFrame(
        np.corrcoef(scaled.T, scores.T)[: len(FEATURES), len(FEATURES) :],
        index=weights.index,
        columns=weights.columns,
    )
    scores = pd.DataFrame(scores, columns=components, index=properties.index)
    return scaled, scores, variance, weights, loadings, scaler


def evaluate_k(scaled):
    models, metrics, by_seed, sizes = {}, [], [], []
    for k in range(2, min(11, len(scaled))):
        fits = [
            KMeans(n_clusters=k, n_init=N_INIT, random_state=seed, algorithm="lloyd").fit(scaled)
            for seed in SEEDS
        ]
        models[k] = fits[0]
        for seed, fit in zip(SEEDS, fits, strict=True):
            silhouette = silhouette_samples(scaled, fit.labels_, metric="euclidean")
            by_seed.append(
                {
                    "k": k,
                    "seed": seed,
                    "inertia": fit.inertia_,
                    "silhouette": float(silhouette.mean()),
                }
            )
            for label, count in enumerate(np.bincount(fit.labels_, minlength=k)):
                sizes.append({"k": k, "seed": seed, "raw_label": label, "n_structures": count})
        ari = [adjusted_rand_score(a.labels_, b.labels_) for a, b in combinations(fits, 2)]
        seeds = by_seed[-len(SEEDS) :]
        metrics.append(
            {
                **seeds[0],
                "silhouette_seed_mean": np.mean([r["silhouette"] for r in seeds]),
                "silhouette_seed_sd": np.std([r["silhouette"] for r in seeds], ddof=1),
                "smallest_cluster": np.bincount(fits[0].labels_).min(),
                "largest_cluster": np.bincount(fits[0].labels_).max(),
                "ari_mean": np.mean(ari),
                "ari_min": min(ari),
            }
        )
    metrics = pd.DataFrame(metrics)
    metrics["inertia_drop_fraction"] = -metrics.inertia.pct_change()
    x = (metrics.k - metrics.k.min()) / (metrics.k.max() - metrics.k.min())
    y = (metrics.inertia - metrics.inertia.iloc[-1]) / (
        metrics.inertia.iloc[0] - metrics.inertia.iloc[-1]
    )
    metrics["elbow_chord_gap"] = 1 - x - y
    return models, metrics, pd.DataFrame(by_seed), pd.DataFrame(sizes)


def annotate(properties, scores, model, activity, scaffolds):
    # Rótulos de apresentação em ordem crescente do centroide de ExactMW.
    ordering = np.argsort(model.cluster_centers_[:, FEATURES.index("ExactMW")])
    labels = np.empty(len(ordering), dtype=int)
    labels[ordering] = np.arange(1, len(ordering) + 1)
    metadata = properties[
        [
            "structure_id",
            "molecule_ids",
            "curated_smiles",
            *FEATURES,
            "MolWt",
            "violations",
            "strict_pass",
            "up_to_one_pass",
        ]
    ]
    annotated = metadata.join(scores).assign(cluster=labels[model.labels_])
    annotated = annotated.merge(
        activity[["structure_id", "pIC50_median"]],
        on="structure_id",
        how="left",
        validate="one_to_one",
    )
    annotated = annotated.merge(
        scaffolds[["structure_id", "scaffold", "has_exact", "decision"]],
        on="structure_id",
        how="left",
        validate="one_to_one",
    )
    centers = pd.DataFrame(model.cluster_centers_[ordering], columns=FEATURES)
    centers.insert(0, "cluster", np.arange(1, len(ordering) + 1))
    return annotated, centers


def summarize(annotated):
    clusters = annotated.groupby("cluster")
    descriptors = clusters[[*FEATURES, "MolWt"]].agg(["mean", "median", "std"])
    descriptors.columns = ["_".join(name) for name in descriptors.columns]
    activity = clusters.pIC50_median.describe().add_prefix("pIC50_")
    counts = clusters.agg(
        n_structures=("structure_id", "size"),
        n_exact_available=("has_exact", "sum"),
        n_supervised=("pIC50_median", "count"),
        n_strict=("strict_pass", "sum"),
        n_up_to_one=("up_to_one_pass", "sum"),
    )
    counts["n_exact_held"] = counts.n_exact_available - counts.n_supervised
    counts["n_without_exact"] = counts.n_structures - counts.n_exact_available
    for key in ("supervised", "strict", "up_to_one"):
        counts[f"fraction_{key}"] = counts[f"n_{key}"] / counts.n_structures
    violations = pd.crosstab(annotated.cluster, annotated.violations).reindex(
        columns=range(5), fill_value=0
    )
    violations.columns = [f"n_violations_{k}" for k in violations]
    cyclic = annotated.loc[annotated.scaffold.notna() & annotated.scaffold.ne("")]
    scaffold_counts = cyclic.groupby(["cluster", "scaffold"]).size().rename("n_structures")
    counts["n_scaffolds"] = (
        cyclic.groupby("cluster").scaffold.nunique().reindex(counts.index, fill_value=0)
    )
    counts["n_without_scaffold"] = counts.n_structures - cyclic.groupby("cluster").size().reindex(
        counts.index, fill_value=0
    )
    return counts.join(
        [violations, descriptors, activity]
    ), scaffold_counts.reset_index().sort_values(
        ["cluster", "n_structures", "scaffold"], ascending=[True, False, True]
    )


def plot(figure_dir, variance, metrics, annotated):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    blue, orange, grey = "#246487", "#A64C29", "#B4BDC4"

    def save(fig, name):
        fig.savefig(figure_dir / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.bar(variance.component, 100 * variance.explained_ratio, color=blue, label="Por componente")
    ax.plot(
        variance.component, 100 * variance.cumulative_ratio, "o-", color=orange, label="Acumulada"
    )
    ax.set(ylabel="Variância explicada (%)", ylim=(0, 106), title="PCA dos oito descritores DESC8")
    ax.legend(loc="center right", frameon=False)
    save(fig, "pca_scree")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for ax, field, title, ylabel in [
        (axes[0], "inertia", "Método do cotovelo", "Inércia"),
        (axes[1], "silhouette", "Silhueta média", "Coeficiente de silhueta"),
    ]:
        ax.plot(metrics.k, metrics[field], "o-", color=blue)
        selected = metrics.loc[metrics.k.eq(SELECTED_K)]
        ax.scatter(selected.k, selected[field], color=orange, s=58, zorder=4, label="k selecionado")
        ax.set(xticks=metrics.k, xlabel="Número de clusters (k)", ylabel=ylabel, title=title)
    axes[1].legend(frameon=False)
    save(fig, "kmeans_k_selection")

    def score_axes(title):
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        ax.set(
            xlabel=f"PC1 ({100 * variance.explained_ratio.iloc[0]:.1f}%)",
            ylabel=f"PC2 ({100 * variance.explained_ratio.iloc[1]:.1f}%)",
            title=title,
        )
        return fig, ax

    fig, ax = score_axes("Scores da PCA por cluster")
    for index, (label, group) in enumerate(annotated.groupby("cluster")):
        color = (blue, orange)[index] if index < 2 else plt.get_cmap("tab10")(index % 10)
        ax.scatter(
            group.PC1,
            group.PC2,
            color=color,
            alpha=0.73,
            s=14,
            label=f"Cluster {label} (n={len(group)})",
        )
    ax.legend(frameon=False)
    save(fig, "pca_scores_clusters")

    fig, ax = score_axes("Scores da PCA e atividade disponível")
    missing = annotated.loc[annotated.pIC50_median.isna()]
    available = annotated.loc[annotated.pIC50_median.notna()]
    ax.scatter(
        missing.PC1,
        missing.PC2,
        color=grey,
        s=15,
        label=f"Sem pIC50 supervisionado (n={len(missing)})",
    )
    points = ax.scatter(
        available.PC1, available.PC2, c=available.pIC50_median, s=17, cmap="viridis", alpha=0.87
    )
    fig.colorbar(points, ax=ax, label=f"pIC50 (n={len(available)})")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "pca_scores_activity")

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    groups = list(available.groupby("cluster"))
    ax.boxplot(
        [g.pIC50_median for _, g in groups],
        tick_labels=[f"Cluster {i}\n(n={len(g)})" for i, g in groups],
    )
    ax.set(ylabel="pIC50", title="Atividade disponível por cluster")
    save(fig, "cluster_activity")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    properties = pd.read_csv(PROPERTIES)
    activity = pd.read_csv(ACTIVITY)
    scaffolds = pd.read_csv(SCAFFOLDS)
    if not properties.structure_id.is_unique or set(scaffolds.structure_id) != set(
        properties.structure_id
    ):
        raise ValueError("Os identificadores de estruturas e scaffolds devem corresponder.")
    if not set(activity.structure_id) <= set(properties.structure_id):
        raise ValueError("A atividade precisa corresponder às estruturas de entrada.")
    properties = properties.sort_values("structure_id", ignore_index=True)
    with threadpool_limits(limits=1):
        scaled, scores, variance, weights, loadings, scaler = fit_pca(properties)
        models, metrics, seeds, sizes = evaluate_k(scaled)
    annotated, centers = annotate(properties, scores, models[SELECTED_K], activity, scaffolds)
    profiles, scaffold_counts = summarize(annotated)
    results = {
        "pca_variance": variance,
        "pca_weights": weights.reset_index(),
        "pca_loadings": loadings.reset_index(),
        "pca_scaler": pd.DataFrame(
            {"descriptor": FEATURES, "mean": scaler.mean_, "scale": scaler.scale_}
        ),
        "pca_input_pearson": properties.loc[:, FEATURES]
        .corr()
        .rename_axis("descriptor")
        .reset_index(),
        "pca_scores": annotated[["structure_id", *scores.columns, "cluster", "pIC50_median"]],
        "kmeans_metrics": metrics,
        "kmeans_seeds": seeds,
        "kmeans_cluster_sizes": sizes,
        "cluster_membership": annotated,
        "cluster_centroids": centers,
        "cluster_profiles": profiles.reset_index(),
        "cluster_scaffolds": scaffold_counts,
    }
    for name, frame in results.items():
        frame.to_csv(TABLES / f"{name}.csv", index=False)
    figures = Path("results/figures")
    figures.mkdir(exist_ok=True)
    plot(figures, variance, metrics, annotated)
    result = {
        "n_structures": len(properties),
        "n_supervised": int(annotated.pIC50_median.notna().sum()),
        "input_features": list(FEATURES),
        "standard_scaler": {"with_mean": True, "with_std": True},
        "pca_solver": "full",
        "k_values": metrics.k.tolist(),
        "selected_k": SELECTED_K,
        "elbow_max_chord_gap_k": int(metrics.loc[metrics.elbow_chord_gap.idxmax(), "k"]),
        "primary_seed": SEEDS[0],
        "stability_seeds": list(SEEDS),
        "n_init": N_INIT,
        "kmeans_algorithm": "lloyd",
        "threads": 1,
        "versions": {
            "python": platform.python_version(),
            **{
                k: version(k)
                for k in (
                    "rdkit",
                    "scikit-learn",
                    "numpy",
                    "pandas",
                    "scipy",
                    "matplotlib",
                    "threadpoolctl",
                )
            },
        },
        "source_sha256": {str(p): sha256(p) for p in (PROPERTIES, ACTIVITY, SCAFFOLDS)},
    }
    Path("results/metrics/chemical_space_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    logging.getLogger(__name__).info(
        "PCA e K-means concluídos para %d estruturas.", len(properties)
    )


if __name__ == "__main__":
    main()
