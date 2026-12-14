import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from quiminformatica.modeling import (
    FEATURES,
    N_FOLDS,
    PROTOCOLS,
    TARGET,
    freeze_splits,
    load_data,
    make_models,
    make_splits,
    scaffold_groups,
    scores,
)


def test_outer_splits_are_deterministic_and_disjoint(tmp_path):
    data = load_data()
    splits = make_splits(data)
    pd.testing.assert_frame_equal(splits, make_splits(data.assign(**{TARGET: -100})))
    manifest = tmp_path / "splits.csv"
    freeze_splits(splits, manifest)
    freeze_splits(splits, manifest)
    with pytest.raises(ValueError, match="diverge"):
        freeze_splits(splits.iloc[:-1], manifest)
    for protocol in PROTOCOLS:
        rows = splits[splits.protocol.eq(protocol)]
        train = rows[rows.partition.eq("train")]
        test = rows[rows.partition.eq("test")]
        assert set(rows.structure_id) == set(data.structure_id)
        assert rows.structure_id.is_unique
        assert set(train.structure_id).isdisjoint(test.structure_id)
        assert 0.15 < len(test) / len(rows) < 0.25
        assert set(train.cv_validation_fold) == set(range(1, N_FOLDS + 1))
        assert test.cv_validation_fold.eq(0).all()
        if protocol == "scaffold":
            assert set(train.scaffold_group).isdisjoint(test.scaffold_group)
            for fold in range(1, N_FOLDS + 1):
                in_fold = train.cv_validation_fold.eq(fold)
                assert set(train.loc[in_fold, "scaffold_group"]).isdisjoint(
                    train.loc[~in_fold, "scaffold_group"]
                )


def test_pipeline_uses_training_only_and_has_expected_features():
    data = load_data()
    train = data.iloc[:10]
    x, y = train.loc[:, FEATURES], train[TARGET]
    assert len(FEATURES) == 8
    assert TARGET not in FEATURES and "MolWt" not in FEATURES
    for name, model in make_models().items():
        assert isinstance(model, Pipeline)
        assert np.isfinite(model.fit(x, y).predict(data.loc[10:12, FEATURES])).all()
        if name in ("Ridge", "SVR"):
            np.testing.assert_allclose(model.named_steps["scaler"].mean_, x.mean())
            assert model.named_steps["scaler"].n_samples_seen_ == len(train)
        if name == "Dummy":
            assert model.predict(x)[0] == pytest.approx(y.median())


def test_acyclic_group_and_regression_metrics():
    data = pd.DataFrame({"scaffold": ["", "c1ccccc1", ""]})
    assert scaffold_groups(data).tolist() == ["<acyclic>", "c1ccccc1", "<acyclic>"]
    assert scores([1, 2, 3], [1, 2, 3]) == {"r2": 1, "rmse": 0, "mae": 0}
    assert scores([1, 2, 3], [0, 0, 0])["r2"] < 0


def test_revised_splits_and_document_predictions_match_eligible_structures():
    from quiminformatica.modeling import ORIGINAL_SPLITS, SPLITS, TABLES, reviewed_splits

    data = load_data()
    original = pd.read_csv(ORIGINAL_SPLITS)
    expected = original[original.structure_id.isin(data.structure_id)].reset_index(drop=True)
    pd.testing.assert_frame_equal(reviewed_splits(data), expected)
    pd.testing.assert_frame_equal(pd.read_csv(SPLITS), expected)
    predictions = pd.read_csv(TABLES / "qsar_document_predictions.csv")
    assert predictions.groupby("Document ChEMBL ID").fold.nunique().eq(1).all()
    for _, group in predictions.groupby("model"):
        assert group.structure_id.is_unique and set(group.structure_id) == set(data.structure_id)
