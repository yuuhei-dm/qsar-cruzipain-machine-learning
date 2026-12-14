"""QSAR com dois protocolos de validação e hiperparâmetros fixos."""

"modelo de regressao"

import json
import logging
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from quiminformatica.audit import sha256
from quiminformatica.chemical_space import ACTIVITY, FEATURES, SCAFFOLDS

TABLES = Path("results/tables")
ORIGINAL_SPLITS = Path("references/qsar_splits_original.csv")
SPLITS = TABLES / "qsar_splits.csv"
TARGET = "pIC50_median"
SEED, N_FOLDS, TEST_SIZE = 42, 5, 0.20
PROTOCOLS = ("random", "scaffold")
ERROR_BINS = [-np.inf, 5.0, 7.0, np.inf]
SIMILARITY_BINS = [0, 0.3, 0.5, 0.7, 1.0]
MORGAN_SPEC = {"radius": 2, "fpSize": 2048, "includeChirality": True}


def load_data():
    structures = pd.read_csv(ACTIVITY)
    scaffolds = pd.read_csv(SCAFFOLDS, keep_default_na=False)
    data = structures.merge(
        scaffolds[["structure_id", "scaffold"]],
        on="structure_id",
        how="left",
        validate="one_to_one",
    )
    data = data.sort_values("structure_id", ignore_index=True)
    if (
        data.curated_smiles.duplicated().any()
        or data.scaffold.isna().any()
        or not np.isfinite(data[[*FEATURES, TARGET]].to_numpy()).all()
    ):
        raise ValueError("Verifique estruturas únicas, scaffolds e valores finitos.")
    return data


def scaffold_groups(data):
    # Moléculas acíclicas usam um único grupo conservador. Nenhuma na entrada atual.
    return data.scaffold.replace("", "<acyclic>")


def make_splits(data):
    indices = np.arange(len(data))
    groups = scaffold_groups(data)
    splits = []
    for protocol in PROTOCOLS:
        if protocol == "scaffold":
            train, test = next(
                GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED).split(
                    indices, groups=groups
                )
            )
            if not set(groups.iloc[train]).isdisjoint(groups.iloc[test]):
                raise ValueError("Há scaffolds compartilhados entre treino e teste.")
            cv = GroupKFold(n_splits=N_FOLDS).split(train, groups=groups.iloc[train])
        else:
            train, test = train_test_split(indices, test_size=TEST_SIZE, random_state=SEED)
            cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(train)
        fold = np.full(len(data), -1, dtype=int)
        fold[test] = 0
        for i, (_, valid) in enumerate(cv, 1):
            fold[train[valid]] = i
        if (fold < 0).any():
            raise ValueError("A divisão não cobre todas as estruturas.")
        splits.append(
            pd.DataFrame(
                {
                    "protocol": protocol,
                    "structure_id": data.structure_id,
                    "scaffold_group": groups,
                    "partition": np.where(fold > 0, "train", "test"),
                    "cv_validation_fold": fold,
                }
            )
        )
    return pd.concat(splits, ignore_index=True)


def reviewed_splits(data):
    """Restringe as atribuições pré-revisão às estruturas ainda elegíveis."""
    original = pd.read_csv(ORIGINAL_SPLITS, keep_default_na=False)
    subset = original.loc[original.structure_id.isin(data.structure_id)].copy()
    expected_groups = scaffold_groups(data).set_axis(data.structure_id)
    if set(subset.protocol) != set(PROTOCOLS):
        raise ValueError("Manifesto sem os protocolos esperados.")
    for protocol, part in subset.groupby("protocol"):
        folds = part.cv_validation_fold
        if (
            not part.structure_id.is_unique
            or set(part.structure_id) != set(data.structure_id)
            or not part.scaffold_group.eq(part.structure_id.map(expected_groups)).all()
            or set(folds) != set(range(N_FOLDS + 1))
            or not part.partition.eq(np.where(folds.eq(0), "test", "train")).all()
        ):
            raise ValueError(f"Divisão histórica incompatível com as estruturas em {protocol}.")
        if (
            protocol == "scaffold"
            and part.groupby("scaffold_group").cv_validation_fold.nunique().gt(1).any()
        ):
            raise ValueError("Scaffold compartilhado entre partições.")
    return subset.reset_index(drop=True)


def evaluate_documents(data):
    groups = data["Document ChEMBL ID"]
    if groups.isna().any() or groups.isin(["", "None"]).any():
        raise ValueError("Validação por documento requer origem identificada.")
    predictions = []
    for fold, (train, test) in enumerate(GroupKFold(N_FOLDS).split(data, groups=groups), 1):
        train_rows, test_rows = data.iloc[train], data.iloc[test]
        for name, model in make_models().items():
            model.fit(train_rows.loc[:, FEATURES], train_rows[TARGET])
            predictions.append(
                test_rows[["structure_id", "Document ChEMBL ID", TARGET]].assign(
                    model=name, fold=fold, predicted=model.predict(test_rows.loc[:, FEATURES])
                )
            )
    table = pd.concat(predictions, ignore_index=True)
    metrics = pd.DataFrame(
        [
            {"model": name, "n": len(part), **scores(part[TARGET], part.predicted)}
            for name, part in table.groupby("model")
        ]
    )
    return table, metrics


def freeze_splits(split_table, path):
    csv_text = split_table.to_csv(index=False)
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(csv_text)
    except FileExistsError:
        if path.read_text(encoding="utf-8") != csv_text:
            raise ValueError("O manifesto existente diverge da divisão calculada.") from None


def make_models():
    return {
        "Dummy": Pipeline([("regressor", DummyRegressor(strategy="median"))]),
        "Ridge": Pipeline([("scaler", StandardScaler()), ("regressor", Ridge(alpha=1.0))]),
        "Random Forest": Pipeline(
            [
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=300,
                        min_samples_leaf=2,
                        max_features=1.0,
                        random_state=SEED,
                        n_jobs=1,
                    ),
                )
            ]
        ),
        "SVR": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale")),
            ]
        ),
    }


def scores(observed, predicted):
    return {
        "r2": r2_score(observed, predicted),
        "rmse": root_mean_squared_error(observed, predicted),
        "mae": mean_absolute_error(observed, predicted),
    }


def train_and_evaluate(data, splits, ridge_coefficients=None):
    x, y = data.loc[:, FEATURES], data[TARGET]
    fold_metrics, test_metrics, predictions = [], [], []
    for protocol, split in splits.groupby("protocol", sort=False):
        fold = (
            split.set_index("structure_id").cv_validation_fold.reindex(data.structure_id).to_numpy()
        )
        training, testing = fold > 0, fold == 0
        for name, model in make_models().items():
            for i in range(1, N_FOLDS + 1):
                validation = fold == i
                fit = training & ~validation
                model.fit(x.loc[fit], y.loc[fit])
                predicted = model.predict(x.loc[validation])
                fold_metrics.append(
                    {
                        "protocol": protocol,
                        "model": name,
                        "fold": i,
                        "n_train": int(fit.sum()),
                        "n_validation": int(validation.sum()),
                        **scores(y.loc[validation], predicted),
                    }
                )
            model.fit(x.loc[training], y.loc[training])
            if name == "Ridge" and ridge_coefficients is not None:
                ridge_coefficients.extend(
                    {"protocol": protocol, "descriptor": key, "coefficient": coefficient}
                    for key, coefficient in zip(
                        FEATURES, model.named_steps["regressor"].coef_, strict=True
                    )
                )
            predicted = model.predict(x.loc[testing])
            test_metrics.append(
                {
                    "protocol": protocol,
                    "model": name,
                    "n_test": int(testing.sum()),
                    **scores(y.loc[testing], predicted),
                }
            )
            pred = data.loc[testing, ["structure_id", "molecule_ids", "scaffold", TARGET]].copy()
            pred = pred.rename(columns={TARGET: "observed"})
            pred = pred.assign(protocol=protocol, model=name, predicted=predicted)
            pred["residual"] = pred.observed - pred.predicted
            predictions.append(pred)
    return (
        pd.DataFrame(fold_metrics),
        pd.DataFrame(test_metrics),
        pd.concat(predictions, ignore_index=True),
    )


def coverage(data, splits):
    generator = rdFingerprintGenerator.GetMorganGenerator(**MORGAN_SPEC)
    fingerprints = {
        r.structure_id: generator.GetFingerprint(Chem.MolFromSmiles(r.curated_smiles))
        for r in data.itertuples(index=False)
    }
    records = []
    for protocol, rows in splits.groupby("protocol", sort=False):
        train = rows.loc[rows.partition.eq("train")]
        test = rows.loc[rows.partition.eq("test")]
        train_ids = train.structure_id.tolist()
        reference = [fingerprints[key] for key in train_ids]
        train_groups = set(train.scaffold_group)
        for row in test.itertuples(index=False):
            values = DataStructs.BulkTanimotoSimilarity(fingerprints[row.structure_id], reference)
            nearest = int(np.argmax(values))
            records.append(
                {
                    "protocol": protocol,
                    "structure_id": row.structure_id,
                    "nearest_train_id": train_ids[nearest],
                    "max_tanimoto": values[nearest],
                    "scaffold_in_train": row.scaffold_group in train_groups,
                }
            )
    return pd.DataFrame(records)


def error_by_band(predictions, column, bins):
    similarity = column == "max_tanimoto"
    labels = (
        ("[0, 0.3]", "(0.3, 0.5]", "(0.5, 0.7]", "(0.7, 1.0]")
        if similarity
        else ("<5", "[5, 7)", ">=7")
    )
    cut = pd.cut(
        predictions[column], bins=bins, labels=labels, include_lowest=True, right=similarity
    )
    group = predictions.assign(band=cut).groupby(["protocol", "model", "band"], observed=False)
    return group.residual.agg(
        n="size",
        mean_error="mean",
        mae=lambda a: a.abs().mean(),
        rmse=lambda a: np.sqrt(a.pow(2).mean()),
    ).reset_index()


def plot(predictions, test_metrics, figures):
    order = list(make_models())
    palette = ["#267299", "#A85135"]
    y = predictions[["observed", "predicted"]]
    low, high = y.min().min() - 0.25, y.max().max() + 0.25
    bound = predictions.residual.abs().max() * 1.10
    for residual in (False, True):
        fig, axes = plt.subplots(
            2, 4, figsize=(12, 6.2), sharex=True, sharey=True, layout="constrained"
        )
        for i, protocol in enumerate(PROTOCOLS):
            for j, model in enumerate(order):
                ax = axes[i, j]
                mask = predictions.protocol.eq(protocol) & predictions.model.eq(model)
                group = predictions.loc[mask]
                rmse = test_metrics.loc[
                    test_metrics.protocol.eq(protocol) & test_metrics.model.eq(model), "rmse"
                ].item()
                second = group.residual if residual else group.predicted
                ax.scatter(group.observed, second, color=palette[i], alpha=0.68, s=14)
                ax.set(xlim=(low, high), title=f"{model} · RMSE {rmse:.2f}")
                if residual:
                    ax.axhline(0, linewidth=0.9, linestyle="--", color="#667784")
                    ax.set_ylim(-bound, bound)
                else:
                    ax.plot(
                        [low, high], [low, high], linewidth=0.9, linestyle="--", color="#667784"
                    )
                    ax.set_ylim(low, high)
                if j == 0:
                    label = "Aleatória" if protocol == "random" else "Bemis–Murcko"
                    ax.set_ylabel(
                        f"{label} (n={len(group)})\n"
                        + ("Resíduo (observado − predito)" if residual else "pIC50 predito")
                    )
                ax.spines[["top", "right"]].set_visible(False)
        fig.supxlabel("pIC50 observado")
        fig.suptitle(
            "Resíduos do teste por protocolo" if residual else "Predições do teste por protocolo"
        )
        name = "qsar_residuals" if residual else "qsar_observed_predicted"
        fig.savefig(figures / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data = load_data()
    split_table = reviewed_splits(data)
    freeze_splits(split_table, SPLITS)
    coefficients = []
    with threadpool_limits(limits=1):
        cv, test, predictions = train_and_evaluate(data, split_table, coefficients)
        document_predictions, document_metrics = evaluate_documents(data)
    cv_summary = cv.groupby(["protocol", "model"])[["r2", "rmse", "mae"]].agg(["mean", "std"])
    cv_summary.columns = ["_".join(pair) for pair in cv_summary.columns]
    cv_summary = cv_summary.reset_index()
    winners = cv_summary.loc[cv_summary.groupby("protocol").rmse_mean.idxmin()]
    coverage_table = coverage(data, split_table)
    predictions = predictions.merge(
        coverage_table, on=["protocol", "structure_id"], validate="many_to_one"
    )
    annotated = split_table.merge(
        data[["structure_id", TARGET]], on="structure_id", validate="many_to_one"
    )
    partition_stats = annotated.groupby(["protocol", "partition"])[TARGET].describe()
    partition_stats["n_scaffolds"] = annotated.groupby(
        ["protocol", "partition"]
    ).scaffold_group.nunique()
    tables = {
        "qsar_document_predictions": document_predictions,
        "qsar_document_metrics": document_metrics,
        "qsar_ridge_coefficients": pd.DataFrame(coefficients),
        "qsar_cv_folds": cv,
        "qsar_cv_summary": cv_summary,
        "qsar_test_metrics": test,
        "qsar_predictions": predictions,
        "qsar_similarity": coverage_table,
        "qsar_error_activity_bands": error_by_band(predictions, "observed", ERROR_BINS),
        "qsar_error_similarity_bands": error_by_band(predictions, "max_tanimoto", SIMILARITY_BINS),
        "qsar_partition_statistics": partition_stats.reset_index(),
    }
    for name, frame in tables.items():
        frame.to_csv(TABLES / f"{name}.csv", index=False)
    figures = Path("results/figures")
    figures.mkdir(exist_ok=True)
    plot(predictions, test, figures)
    result = {
        "n_structures": len(data),
        "features": list(FEATURES),
        "target": TARGET,
        "random_state": SEED,
        "n_folds": N_FOLDS,
        "assignment_origin": str(ORIGINAL_SPLITS),
        "document_validation": {
            "method": "GroupKFold",
            "group": "Document ChEMBL ID",
            "n_folds": N_FOLDS,
            "metrics": "pooled out-of-fold predictions",
        },
        "test_size": TEST_SIZE,
        "splitters": {
            "random": "train_test_split and KFold",
            "scaffold": "GroupShuffleSplit and GroupKFold",
        },
        "selected_by_training_cv_mean_rmse": dict(
            zip(winners.protocol, winners.model, strict=True)
        ),
        "fixed_model_parameters": {
            name: {step: estimator.get_params() for step, estimator in pipeline.steps}
            for name, pipeline in make_models().items()
        },
        "morgan_diagnostic_only": MORGAN_SPEC,
        "versions": {
            "python": platform.python_version(),
            **{
                k: version(k)
                for k in ("rdkit", "scikit-learn", "numpy", "pandas", "matplotlib", "threadpoolctl")
            },
        },
        "sha256": {
            str(p): sha256(p)
            for p in (
                ACTIVITY,
                SCAFFOLDS,
                SPLITS,
                ORIGINAL_SPLITS,
                TABLES / "qsar_cv_folds.csv",
                TABLES / "qsar_predictions.csv",
            )
        },
    }
    Path("results/metrics/qsar_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    logging.getLogger(__name__).info("QSAR concluído para %d estruturas.", len(data))


if __name__ == "__main__":
    main()
