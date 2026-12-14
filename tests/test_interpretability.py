import numpy as np
import pandas as pd
import pytest

from quiminformatica.interpretability import (
    stratified_errors,
    summarize_importance,
    validation_masks,
    verify_provenance,
)


def test_validation_masks_leave_test_untouched():
    data = pd.DataFrame({"structure_id": ["C", "D", "A", "B"]})
    splits = pd.DataFrame(
        {
            "structure_id": ["A", "B", "C", "D"],
            "cv_validation_fold": [1, 2, 0, 1],
        }
    )
    train, validation = validation_masks(data, splits, 1)
    assert train.tolist() == [False, False, False, True]
    assert validation.tolist() == [False, True, True, False]
    with pytest.raises(ValueError, match="incompleta"):
        validation_masks(data, splits.iloc[1:], 1)


def test_importance_uses_fold_means_and_preserves_negative_values():
    rows = pd.DataFrame(
        {
            "protocol": "scaffold",
            "model": "SVR",
            "descriptor": "TPSA",
            "fold": [1, 1, 2, 2, 2],
            "delta_rmse": [-1.0, 0.0, 1.0, 1.0, 1.0],
        }
    )
    folds, summary = summarize_importance(rows)
    assert folds.mean_delta_rmse.tolist() == [-0.5, 1]
    result = summary.iloc[0]
    assert result.mean_delta_rmse == pytest.approx(0.25)
    assert result.sd_between_folds == pytest.approx(np.std([-0.5, 1], ddof=1))
    assert result.n_positive_folds == 1
    assert result.n_folds == 2


def test_errors_use_signed_residual_and_keep_group_sizes():
    predictions = pd.DataFrame(
        {
            "protocol": "random",
            "model": "SVR",
            "cluster": [1, 1, 2],
            "residual": [-2.0, 1.0, 0.0],
            "observed": [4, 6, 7],
            "max_tanimoto": [0.3, 0.7, 0.9],
        }
    )
    errors = stratified_errors(predictions, "cluster")
    assert errors.n.tolist() == [2, 1]
    assert errors.iloc[0].mean_error == -0.5
    assert errors.iloc[0].mae == 1.5
    assert errors.iloc[0].rmse == pytest.approx(np.sqrt(2.5))


def test_qsar_provenance():
    verify_provenance()


def test_missing_validation_fold_is_rejected_before_fitting():
    from quiminformatica.interpretability import CV, permutations

    cv = pd.read_csv(CV)
    index = cv.loc[cv.model.eq("SVR")].index[0]
    with pytest.raises(ValueError, match="incompletos"):
        permutations(pd.DataFrame(), pd.DataFrame(), cv.drop(index))
