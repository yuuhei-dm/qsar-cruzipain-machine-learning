import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from quiminformatica.tutorial_alignment import (
    PCA_INPUTS,
    SPLITS,
    TARGET,
    THRESHOLD,
    biplot_coordinates,
    classification_metrics,
    classifiers,
    descriptor_direction,
    load_data,
    summarize_validation,
    validate_classes,
)


def test_existing_splits_have_both_classes_in_every_partition():
    data = load_data()
    data["active"] = data[TARGET].ge(THRESHOLD).astype(int)
    splits = pd.read_csv(SPLITS)
    distribution = validate_classes(data, splits)
    assert len(distribution) == 25
    assert distribution[["n_active", "n_less_active"]].min().min() > 0
    assert distribution.iloc[0].n_active + distribution.iloc[0].n_less_active == len(data)
    with pytest.raises(ValueError, match="Falta uma classe"):
        validate_classes(data.assign(active=0), splits)


def test_metrics_and_univariate_direction():
    y = [0, 0, 1, 1]
    assert descriptor_direction([3, 2, 1, 0], y) == (-1, 0)
    assert descriptor_direction([0, 0, 0, 0], y) == (1, 0.5)
    out = classification_metrics(y, [0, 0, 0, 0], [0.5] * 4)
    assert out["tn"] == 2 and out["fn"] == 2
    assert out["roc_auc"] == out["average_precision"] == out["balanced_accuracy"] == 0.5
    assert out["sensitivity"] == out["precision"] == out["f1"] == 0
    assert out["specificity"] == 1


def test_biplot_scaling_preserves_rank_two_reconstruction():
    scores, weights, loadings, variance = [pd.read_csv(path) for path in PCA_INPUTS]
    weights = weights.set_index("descriptor")
    scaled, arrows = biplot_coordinates(scores, weights, variance)
    np.testing.assert_allclose(scaled.std(), 1, atol=1e-12)
    np.testing.assert_allclose(
        scaled @ arrows.T, scores[["PC1", "PC2"]] @ weights[["PC1", "PC2"]].T
    )
    correlation = loadings.set_index("descriptor")[["PC1", "PC2"]]
    assert np.max(np.linalg.norm(correlation.to_numpy(), axis=1)) <= 1


def test_model_selection_uses_cv_auc_first_and_fixed_pipelines():
    values = []
    for label, auc, ap in [("A", 0.8, 0.7), ("B", 0.8, 0.8), ("C", 0.7, 0.9)]:
        values.append(
            {
                "protocol": "random",
                "model": label,
                **classification_metrics([0, 1], [0, 1], [0, 1]),
                "roc_auc": auc,
                "average_precision": ap,
            }
        )
    assert summarize_validation(pd.DataFrame(values)).model.tolist() == ["B", "A", "C"]
    models = classifiers()
    assert all(isinstance(model, Pipeline) for model in models.values())
    assert "scaler" in models["SVC"].named_steps
    assert "scaler" in models["Logistic Regression"].named_steps
