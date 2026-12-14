import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from quiminformatica.chemical_space import (
    ACTIVITY,
    FEATURES,
    PROPERTIES,
    SCAFFOLDS,
    SELECTED_K,
    annotate,
    evaluate_k,
    fit_pca,
    summarize,
)


def test_all_eight_features_and_orthonormal_weights():
    source = pd.read_csv(PROPERTIES)
    scaled, scores, variance, weights, loadings, _ = fit_pca(source)
    assert len(FEATURES) == scaled.shape[1] == scores.shape[1] == 8
    np.testing.assert_allclose(scaled.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(scaled.std(axis=0), 1, atol=1e-12)
    np.testing.assert_allclose(weights.T @ weights, np.eye(8), atol=1e-12)
    assert variance.cumulative_ratio.iloc[-1] == pytest.approx(1)
    assert loadings.abs().max().max() <= 1
    extraneous = source.assign(pIC50_median=np.arange(len(source)), MolWt=-1, violations=200)
    np.testing.assert_allclose(fit_pca(extraneous)[0], scaled)


@pytest.mark.parametrize("invalid", [0, np.nan, np.inf])
def test_invalid_matrix_rejected(invalid):
    source = pd.read_csv(PROPERTIES)
    source[FEATURES[0]] = invalid
    with pytest.raises(ValueError, match="variância"):
        fit_pca(source)


def test_clusters_are_reproducible_and_annotations_conserve_rows():
    source = pd.read_csv(PROPERTIES)
    activity = pd.read_csv(ACTIVITY)
    scaffolds = pd.read_csv(SCAFFOLDS)
    scaled, scores, *_ = fit_pca(source)
    with threadpool_limits(limits=1):
        models, metrics, seeds, sizes = evaluate_k(scaled)
        repeat, *_ = evaluate_k(scaled)
    assert metrics.k.tolist() == list(range(2, 11))
    assert metrics.silhouette.between(-1, 1).all()
    assert sizes.groupby(["k", "seed"]).n_structures.sum().eq(len(source)).all()
    assert len(seeds) == 45
    np.testing.assert_array_equal(models[SELECTED_K].labels_, repeat[SELECTED_K].labels_)
    annotated, centers = annotate(source, scores, models[SELECTED_K], activity, scaffolds)
    profiles, skeletons = summarize(annotated)
    assert annotated.structure_id.is_unique
    assert (
        len(annotated) == len(source) == profiles.n_structures.sum() == skeletons.n_structures.sum()
    )
    assert profiles.n_supervised.sum() == len(activity)
    assert profiles.n_exact_held.sum() + profiles.n_without_exact.sum() == len(source) - len(
        activity
    )
    assert centers.ExactMW.is_monotonic_increasing
