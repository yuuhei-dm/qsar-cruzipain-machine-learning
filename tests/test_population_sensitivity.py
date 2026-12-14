import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from quiminformatica.population_sensitivity import (
    ACTIVITY,
    PROPERTIES,
    TABLES,
    distribution_statistics,
    pca_comparison,
    populations,
)


def test_population_membership_and_lipinski_counts():
    groups = populations(pd.read_csv(PROPERTIES), pd.read_csv(ACTIVITY))
    assert len(groups["supervised"]) == len(pd.read_csv(ACTIVITY))
    included = set(groups["supervised"].structure_id)
    outside = set(groups["outside_qsar"].structure_id)
    assert included.isdisjoint(outside)
    assert included | outside == set(groups["complete"].structure_id)
    stats, violations = distribution_statistics(groups)
    assert len(stats) == 24
    assert stats["median"].between(stats.q1, stats.q3).all()
    bins = violations.loc[violations.violations.ne("up_to_one")]
    totals = bins.groupby("population").fraction.sum()
    np.testing.assert_allclose(totals, 1)
    with pytest.raises(ValueError, match="subconjunto"):
        populations(groups["complete"], pd.DataFrame({"structure_id": ["unknown"]}))


def test_pca_agreement_is_invariant_to_original_sign_convention():
    subset = populations(pd.read_csv(PROPERTIES), pd.read_csv(ACTIVITY))["supervised"]
    weights = pd.read_csv(TABLES / "pca_weights.csv").set_index("descriptor")
    loadings = pd.read_csv(TABLES / "pca_loadings.csv").set_index("descriptor")
    variance = pd.read_csv(TABLES / "pca_variance.csv")
    scores = pd.read_csv(TABLES / "pca_scores.csv")
    scaled, new_scores, original, *_ = pca_comparison(subset, weights, loadings, variance, scores)
    flipped = pca_comparison(
        subset,
        weights.assign(PC1=-weights.PC1),
        loadings.assign(PC1=-loadings.PC1),
        variance,
        scores.assign(PC1=-scores.PC1),
    )
    np.testing.assert_allclose(scaled.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(scaled.std(axis=0), 1, atol=1e-12)
    np.testing.assert_allclose(flipped[1].PC1, -new_scores.PC1)
    np.testing.assert_allclose(flipped[2].aligned_weight_cosine, original.aligned_weight_cosine)
    np.testing.assert_allclose(
        flipped[2].score_pearson_same_structures, original.score_pearson_same_structures
    )
    assert original.cumulative_ratio_supervised.iloc[-1] == pytest.approx(1)


def test_exported_cluster_comparison_uses_same_structures_and_alignment():
    original = pd.read_csv(TABLES / "pca_scores.csv").set_index("structure_id")
    comparison = pd.read_csv(TABLES / "sensitivity_supervised_scores_clusters.csv")
    seeds = pd.read_csv(TABLES / "sensitivity_cluster_seeds.csv")
    assert set(comparison.structure_id) == set(pd.read_csv(ACTIVITY).structure_id)
    assert comparison.structure_id.is_unique
    np.testing.assert_array_equal(
        comparison.original_cluster,
        original.loc[comparison.structure_id, "cluster"],
    )
    ari = adjusted_rand_score(comparison.original_cluster, comparison.refitted_cluster)
    assert ari == pytest.approx(seeds.loc[seeds.seed.eq(42), "ari_vs_original_restricted"].item())
    assert ari == adjusted_rand_score(comparison.original_cluster, 3 - comparison.refitted_cluster)
