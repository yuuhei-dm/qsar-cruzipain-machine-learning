"""Etapa 7: sensibilidade exploratória à seleção das estruturas supervisionadas."""

import json
import logging
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

from quiminformatica.chemical_space import ACTIVITY, FEATURES, PROPERTIES, TABLES, fit_pca
from quiminformatica.interpretability import save

COLORS = {"complete": "#535F69", "supervised": "#1C7197", "outside_qsar": "#AB4F2A"}
LABELS = {"complete": "Base completa", "supervised": "No QSAR", "outside_qsar": "Fora do QSAR"}
AXES = ("PC1", "PC2")
DESCRIPTOR_LABELS = {
    "SlogP": "SlogP",
    "TPSA": "TPSA (Å²)",
    "ExactMW": "Massa exata (Da)",
    "NumRotatableBonds": "Ligações rotáveis",
    "NumHBD": "Doadores de H",
    "NumHBA": "Aceitadores de H",
    "NumAromaticRings": "Anéis aromáticos",
    "FractionCSP3": "Fração C sp³",
}


def populations(properties, activity):
    if (
        not properties.structure_id.is_unique
        or not activity.structure_id.is_unique
        or not set(activity.structure_id) <= set(properties.structure_id)
    ):
        raise ValueError(
            "A correspondência de estruturas deve ser única e o QSAR deve ser um subconjunto."
        )
    full = properties.sort_values("structure_id", ignore_index=True)
    mask = full.structure_id.isin(activity.structure_id)
    return {
        "complete": full,
        "supervised": full.loc[mask].copy(),
        "outside_qsar": full.loc[~mask].copy(),
    }


def distribution_statistics(groups):
    rows, violations = [], []
    for key in FEATURES:
        included, outside = groups["supervised"][key], groups["outside_qsar"][key]
        whole = groups["complete"][key]
        difference = included.median() - outside.median()
        iqr = whole.quantile(0.75) - whole.quantile(0.25)
        distance = wasserstein_distance(included, outside)
        for population, frame in groups.items():
            values = frame[key]
            rows.append(
                {
                    "population": population,
                    "descriptor": key,
                    "n": len(values),
                    "q1": values.quantile(0.25),
                    "median": values.median(),
                    "q3": values.quantile(0.75),
                    "mean": values.mean(),
                    "population_sd": values.std(ddof=0),
                    "included_minus_outside_median": difference
                    if population == "supervised"
                    else np.nan,
                    "included_outside_wasserstein_over_full_iqr": distance / iqr
                    if population == "supervised" and iqr > 0
                    else np.nan,
                }
            )
    for population, frame in groups.items():
        count = frame.violations.value_counts().reindex(range(5), fill_value=0)
        for label, n in [*count.items(), ("up_to_one", int(count.loc[:1].sum()))]:
            violations.append(
                {
                    "population": population,
                    "violations": label,
                    "n_structures": n,
                    "n_population": len(frame),
                    "fraction": n / len(frame),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(violations)


def pca_comparison(subset, original_weights, original_loadings, original_variance, original_scores):
    scaled, scores, variance, weights, loadings, _ = fit_pca(subset)
    original_weights = original_weights.reindex(weights.index)
    original_loadings = original_loadings.reindex(weights.index)
    similarity = original_weights.T @ weights
    diagonal = pd.Series(np.diag(similarity), index=weights.columns)
    direction = pd.Series(np.where(diagonal < 0, -1, 1), index=weights.columns)
    scores = scores.mul(direction)
    weights = weights.mul(direction)
    loadings = loadings.mul(direction)
    old_common = original_scores.set_index("structure_id").loc[subset.structure_id, scores.columns]
    old_common.index = scores.index
    comparison = original_variance.merge(
        variance, on="component", suffixes=("_complete", "_supervised")
    )
    comparison["aligned_weight_cosine"] = diagonal.abs().to_numpy()
    comparison["nearest_original_component"] = similarity.abs().idxmax(axis=0).to_numpy()
    comparison["supervised_sign_multiplier"] = direction.to_numpy()
    comparison["score_pearson_same_structures"] = old_common.corrwith(scores).to_numpy()
    plane = similarity.loc[list(AXES), list(AXES)]
    angles = np.degrees(np.arccos(np.clip(np.linalg.svd(plane, compute_uv=False), 0, 1)))
    contribution = []
    for component in scores:
        for key in FEATURES:
            contribution.append(
                {
                    "component": component,
                    "descriptor": key,
                    "loading_complete": original_loadings.at[key, component],
                    "loading_supervised_aligned": loadings.at[key, component],
                    "contribution_pct_complete": 100 * original_weights.at[key, component] ** 2,
                    "contribution_pct_supervised": 100 * weights.at[key, component] ** 2,
                }
            )
    return scaled, scores, comparison, loadings, pd.DataFrame(contribution), angles


def relabel_by_mass(model):
    order = np.argsort(model.cluster_centers_[:, FEATURES.index("ExactMW")])
    labels = np.empty(len(order), dtype=int)
    labels[order] = np.arange(1, len(order) + 1)
    return labels[model.labels_]


def compare_clusters(
    subset, refitted_scale, original_scale, original_labels, settings, original_silhouette
):
    seeds = settings["stability_seeds"]
    fits = [
        KMeans(
            n_clusters=settings["selected_k"],
            n_init=settings["n_init"],
            random_state=seed,
            algorithm=settings["kmeans_algorithm"],
        ).fit(refitted_scale)
        for seed in seeds
    ]
    chosen = fits[seeds.index(settings["primary_seed"])]
    labels = relabel_by_mass(chosen)
    stability = [adjusted_rand_score(a.labels_, b.labels_) for a, b in combinations(fits, 2)]
    concordance = adjusted_rand_score(original_labels, labels)
    diagnostics = [
        {
            "n": settings["n_structures"],
            "partition": "original",
            "scaler": "complete",
            "silhouette": original_silhouette,
        }
    ]
    for name, values in [("complete", original_scale), ("supervised", refitted_scale)]:
        for partition, partition_labels in [
            ("original_restricted", original_labels),
            ("refitted", labels),
        ]:
            diagnostics.append(
                {
                    "n": len(subset),
                    "partition": partition,
                    "scaler": name,
                    "silhouette": silhouette_score(values, partition_labels),
                }
            )
    seeds_table = pd.DataFrame(
        {
            "seed": seeds,
            "silhouette_supervised_scale": [
                silhouette_score(refitted_scale, m.labels_) for m in fits
            ],
            "ari_vs_original_restricted": [
                adjusted_rand_score(original_labels, m.labels_) for m in fits
            ],
            "ari_stability_mean": np.mean(stability),
            "ari_stability_min": min(stability),
        }
    )
    return labels, pd.DataFrame(diagnostics), seeds_table, concordance


def cluster_profiles(full, subset, original, refitted):
    groups = {
        "original_complete": full.assign(cluster=original.reindex(full.structure_id).to_numpy()),
        "original_restricted": subset.assign(
            cluster=original.reindex(subset.structure_id).to_numpy()
        ),
        "refitted_supervised": subset.assign(cluster=refitted),
    }
    rows = []
    for population, frame in groups.items():
        for cluster, member in frame.groupby("cluster"):
            rows.append(
                {
                    "partition": population,
                    "cluster": cluster,
                    "n": len(member),
                    **{f"{key}_median": member[key].median() for key in (*FEATURES, "MolWt")},
                    "strict_fraction": member.strict_pass.mean(),
                    "up_to_one_fraction": member.up_to_one_pass.mean(),
                }
            )
    return pd.DataFrame(rows)


def plot_distributions(groups, lipinski, figures):
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2), layout="constrained")
    for ax, key in zip(axes.flat, FEATURES, strict=True):
        full = groups["complete"][key]
        bins = (
            np.arange(full.min() - 0.5, full.max() + 1.5)
            if key.startswith("Num")
            else np.histogram_bin_edges(full, bins=18)
        )
        for population, values in groups.items():
            x = values[key]
            ax.hist(
                x,
                bins=bins,
                weights=np.ones(len(x)) / len(x),
                histtype="step",
                linewidth=1.45,
                color=COLORS[population],
                label=f"{LABELS[population]} (n={len(x)})",
            )
        ax.set_xlabel(DESCRIPTOR_LABELS[key])
        ax.spines[["top", "right"]].set_visible(False)
    fig.supylabel("Fração da população por intervalo")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    save(fig, figures, "sensitivity_descriptor_histograms")

    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    for i, (population, values) in enumerate(groups.items()):
        table = lipinski.loc[
            lipinski.population.eq(population) & lipinski.violations.ne("up_to_one")
        ]
        ax.bar(
            np.arange(5) + (i - 1) * 0.23,
            100 * table.fraction,
            width=0.23,
            color=COLORS[population],
            label=f"{LABELS[population]} (n={len(values)})",
        )
    ax.set(
        xticks=range(5),
        xlabel="Número de violações de Lipinski",
        ylabel="Estruturas (%)",
        title="Violações de Lipinski por população",
    )
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, figures, "sensitivity_lipinski")


def plot_pca(original_scores, subset, comparison, loadings, figures):
    fig, ax = plt.subplots(figsize=(7.5, 5.2), layout="constrained")
    included = original_scores.structure_id.isin(subset.structure_id)
    for mask, key in [(~included, "outside_qsar"), (included, "supervised")]:
        group = original_scores.loc[mask]
        ax.scatter(
            group.PC1,
            group.PC2,
            color=COLORS[key],
            s=15,
            alpha=0.60,
            label=f"{LABELS[key]} (n={len(group)})",
            edgecolors="none",
        )
    original = 100 * comparison.explained_ratio_complete
    ax.set(
        xlabel=f"PC1 original ({original.iloc[0]:.2f}%)",
        ylabel=f"PC2 original ({original.iloc[1]:.2f}%)",
        title="Seleção para QSAR nos eixos da PCA original",
    )
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, figures, "sensitivity_original_pca")

    fig, (ax, cumulative) = plt.subplots(1, 2, figsize=(10.5, 5.2), layout="constrained")
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="#9CA8AF", lw=0.8))
    ax.axhline(0, color="#C0C9CB", lw=0.8)
    ax.axvline(0, color="#C0C9CB", lw=0.8)
    labels = dict(
        zip(
            FEATURES,
            (
                "SlogP",
                "TPSA",
                "ExactMW",
                "Ligações rotáveis",
                "HBD",
                "HBA",
                "Anéis aromáticos",
                "Fração C sp³",
            ),
            strict=True,
        )
    )
    positions = dict(
        zip(loadings.PC2.sort_values().index, np.linspace(-0.86, 0.93, len(FEATURES)), strict=True)
    )
    for key, row in loadings.iterrows():
        ax.annotate(
            "",
            (row.PC1, row.PC2),
            (0, 0),
            arrowprops={"arrowstyle": "->", "color": "#AB4F2A", "lw": 1.3},
        )
        ax.annotate(
            labels[key],
            (row.PC1, row.PC2),
            (1.10, positions[key]),
            fontsize=8,
            va="center",
            color="#65341F",
            arrowprops={"arrowstyle": "-", "color": "#AA8B7E", "lw": 0.7},
        )
    ratio = 100 * comparison.explained_ratio_supervised
    ax.set(
        xlabel=f"PC1 ({ratio.iloc[0]:.2f}%)",
        ylabel=f"PC2 ({ratio.iloc[1]:.2f}%)",
        xlim=(-1.13, 1.68),
        ylim=(-1.13, 1.13),
        title=f"Círculo de correlações · {len(subset)} estruturas",
    )
    ax.set_aspect("equal")
    for key in ("complete", "supervised"):
        cumulative.plot(
            comparison.component,
            100 * comparison[f"cumulative_ratio_{key}"],
            "o-",
            color=COLORS[key],
            label=LABELS[key],
        )
    cumulative.set(
        xlabel="Componente",
        ylabel="Variância acumulada (%)",
        title="Comparação das duas PCAs",
        ylim=(40, 103),
    )
    cumulative.legend(frameon=False)
    cumulative.spines[["top", "right"]].set_visible(False)
    save(fig, figures, "sensitivity_refitted_pca")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    groups = populations(pd.read_csv(PROPERTIES), pd.read_csv(ACTIVITY))
    full, subset = groups["complete"], groups["supervised"]
    weights, loadings, scale = [
        pd.read_csv(TABLES / f"pca_{part}.csv").set_index("descriptor")
        for part in ("weights", "loadings", "scaler")
    ]
    variance = pd.read_csv(TABLES / "pca_variance.csv")
    original_scores = pd.read_csv(TABLES / "pca_scores.csv")
    if not original_scores.structure_id.is_unique or set(original_scores.structure_id) != set(
        full.structure_id
    ):
        raise ValueError("Os scores originais devem corresponder à base completa.")
    original = original_scores.set_index("structure_id").cluster
    settings = json.loads((TABLES.parent / "metrics/chemical_space_summary.json").read_text())
    original_silhouette = (
        pd.read_csv(TABLES / "kmeans_metrics.csv")
        .set_index("k")
        .loc[settings["selected_k"], "silhouette"]
    )
    old_scaled = (subset.loc[:, FEATURES] - scale["mean"]) / scale["scale"]
    with threadpool_limits(limits=1):
        scaled, scores, comparison, correlations, contributions, angles = pca_comparison(
            subset, weights, loadings, variance, original_scores
        )
        labels, diagnostics, seeds, concordance = compare_clusters(
            subset,
            scaled,
            old_scaled,
            original.reindex(subset.structure_id),
            settings,
            original_silhouette,
        )
    comparison["pc1_pc2_plane_angle_deg"] = [*angles, *([np.nan] * (len(comparison) - len(angles)))]
    statistics, lipinski = distribution_statistics(groups)
    joined = (
        subset[["structure_id", "molecule_ids"]]
        .join(scores)
        .assign(
            original_cluster=original.reindex(subset.structure_id).to_numpy(),
            refitted_cluster=labels,
        )
    )
    for name, table in {
        "descriptor_distributions": statistics,
        "lipinski": lipinski,
        "pca_comparison": comparison,
        "pca_contributions": contributions,
        "supervised_scores_clusters": joined,
        "cluster_silhouettes": diagnostics,
        "cluster_seeds": seeds,
        "cluster_profiles": cluster_profiles(full, subset, original, labels),
    }.items():
        table.to_csv(TABLES / f"sensitivity_{name}.csv", index=False)
    figures = TABLES.parent / "figures"
    figures.mkdir(exist_ok=True)
    plot_distributions(groups, lipinski, figures)
    plot_pca(original_scores, subset, comparison, correlations, figures)
    logging.getLogger(__name__).info(
        "Comparação de %d estruturas, %d no QSAR. ARI de %.3f.", len(full), len(subset), concordance
    )


if __name__ == "__main__":
    main()
