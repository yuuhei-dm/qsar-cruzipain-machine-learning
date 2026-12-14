"""Importância nos folds congelados e integração das predições já exportadas."""

"importancia das variaveis"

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
from sklearn.inspection import permutation_importance
from sklearn.metrics import root_mean_squared_error
from threadpoolctl import threadpool_limits

from quiminformatica.audit import sha256
from quiminformatica.modeling import (
    ERROR_BINS,
    FEATURES,
    N_FOLDS,
    PROTOCOLS,
    SIMILARITY_BINS,
    SPLITS,
    TABLES,
    TARGET,
    error_by_band,
    load_data,
    make_models,
)

MODELS = ("Random Forest", "SVR")
N_REPEATS = 20
PERMUTATION_SEED = 42
QSAR_MANIFEST = Path("results/metrics/qsar_summary.json")
CV = TABLES / "qsar_cv_folds.csv"
PREDICTIONS = TABLES / "qsar_predictions.csv"
CLUSTERS = TABLES / "cluster_membership.csv"


def verify_provenance():
    manifest = json.loads(QSAR_MANIFEST.read_text())
    if any(sha256(Path(path)) != checksum for path, checksum in manifest["sha256"].items()):
        raise ValueError("As entradas ou divisões mudaram desde o QSAR.")
    models = make_models()
    for name in MODELS:
        parameters = {key: estimator.get_params() for key, estimator in models[name].steps}
        if parameters != manifest["fixed_model_parameters"][name]:
            raise ValueError(f"Parâmetros diferentes dos registrados para {name}.")


def validation_masks(data, split, fold):
    assignment = split.set_index("structure_id").cv_validation_fold.reindex(data.structure_id)
    if assignment.isna().any():
        raise ValueError("Divisão incompleta para os dados supervisionados.")
    return assignment.gt(0).to_numpy() & assignment.ne(fold).to_numpy(), assignment.eq(
        fold
    ).to_numpy()


def permutations(data, splits, frozen_cv):
    expected = pd.MultiIndex.from_product([PROTOCOLS, MODELS, range(1, N_FOLDS + 1)])
    keys = pd.MultiIndex.from_frame(
        frozen_cv.loc[frozen_cv.model.isin(MODELS), ["protocol", "model", "fold"]]
    )
    if (
        not keys.is_unique
        or not expected.difference(keys).empty
        or not keys.difference(expected).empty
    ):
        raise ValueError("Resultados de validação incompletos ou duplicados.")
    x, y = data.loc[:, FEATURES], data[TARGET]
    rows = []
    for protocol, split in splits.groupby("protocol", sort=False):
        models = make_models()
        cv = frozen_cv.loc[frozen_cv.protocol.eq(protocol)]
        for name in MODELS:
            model = models[name]
            for record in cv.loc[cv.model.eq(name)].itertuples(index=False):
                train, validation = validation_masks(data, split, record.fold)
                if (
                    int(train.sum()) != record.n_train
                    or int(validation.sum()) != record.n_validation
                ):
                    raise ValueError("As contagens do fold divergem da validação registrada.")
                model.fit(x.loc[train], y.loc[train])
                rmse = root_mean_squared_error(y.loc[validation], model.predict(x.loc[validation]))
                if not np.isclose(rmse, record.rmse, rtol=1e-8, atol=1e-10):
                    raise ValueError(
                        f"O RMSE reconstruído diverge para {protocol}, {name}, fold {record.fold}."
                    )
                seed = PERMUTATION_SEED + record.fold
                result = permutation_importance(
                    model,
                    x.loc[validation],
                    y.loc[validation],
                    scoring="neg_root_mean_squared_error",
                    n_repeats=N_REPEATS,
                    random_state=seed,
                    n_jobs=1,
                )
                for descriptor, values in zip(FEATURES, result.importances, strict=True):
                    rows.extend(
                        {
                            "protocol": protocol,
                            "model": name,
                            "fold": record.fold,
                            "descriptor": descriptor,
                            "repeat": i,
                            "permutation_seed": seed,
                            "n_validation": record.n_validation,
                            "baseline_rmse": rmse,
                            "delta_rmse": value,
                        }
                        for i, value in enumerate(values, 1)
                    )
    return pd.DataFrame(rows)


def summarize_importance(repeats):
    keys = ["protocol", "model", "descriptor"]
    by_fold = repeats.groupby([*keys, "fold"], as_index=False).delta_rmse.agg(
        mean_delta_rmse="mean", sd_permutations="std"
    )
    summary = by_fold.groupby(keys, as_index=False).agg(
        mean_delta_rmse=("mean_delta_rmse", "mean"),
        sd_between_folds=("mean_delta_rmse", "std"),
        mean_sd_within_fold=("sd_permutations", "mean"),
        n_folds=("fold", "size"),
        n_positive_folds=("mean_delta_rmse", lambda values: int(values.gt(0).sum())),
    )
    return by_fold, summary


def stratified_errors(predictions, column):
    return predictions.groupby(["protocol", "model", column], as_index=False).agg(
        n=("residual", "size"),
        mean_error=("residual", "mean"),
        mae=("residual", lambda a: a.abs().mean()),
        rmse=("residual", lambda a: np.sqrt(a.pow(2).mean())),
        median_pIC50=("observed", "median"),
        median_similarity=("max_tanimoto", "median"),
    )


def plot_importance(summary, correlations, figures):
    colors = ("#257493", "#A14F32")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharex=True, layout="constrained")
    for i, protocol in enumerate(PROTOCOLS):
        for j, model in enumerate(MODELS):
            ax = axes[i, j]
            current = summary.loc[summary.protocol.eq(protocol) & summary.model.eq(model)]
            current = current.set_index("descriptor").reindex(FEATURES)
            ax.errorbar(
                current.mean_delta_rmse,
                np.arange(len(FEATURES)),
                xerr=current.sd_between_folds,
                fmt="o",
                color=colors[i],
                capsize=2,
            )
            ax.axvline(0, color="#A4ADAF", linewidth=0.8)
            ax.set_yticks(np.arange(len(FEATURES)), FEATURES)
            ax.invert_yaxis()
            label = "Aleatória" if protocol == "random" else "Bemis–Murcko"
            ax.set_title(f"{model} · {label}")
    fig.supxlabel("Aumento de RMSE após permutação (pIC50)")
    fig.suptitle("Importância nos folds de validação · média ± DP entre folds")
    save(fig, figures, "permutation_importance")

    matrix = correlations.to_numpy()
    labels = [*FEATURES, "pIC50"]
    fig, ax = plt.subplots(figsize=(8.6, 6.5), layout="constrained")
    heatmap = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i, j in np.ndindex(matrix.shape):
        ax.text(
            j,
            i,
            f"{matrix[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if abs(matrix[i, j]) > 0.64 else "#172129",
        )
    ax.set_title("Correlação de Spearman no conjunto supervisionado")
    fig.colorbar(heatmap, ax=ax, label="ρ de Spearman", shrink=0.85)
    save(fig, figures, "spearman_descriptors_pic50")


def save(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_errors(predictions, figures):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), layout="constrained", sharey="col")
    for i, protocol in enumerate(PROTOCOLS):
        subset = predictions.loc[predictions.protocol.eq(protocol)]
        label = "Aleatória" if protocol == "random" else "Bemis–Murcko"
        for j, (col, title) in enumerate(
            [("observed", "pIC50 observado"), ("max_tanimoto", "Tanimoto máximo ao treino")]
        ):
            ax = axes[i, j]
            for model, color in zip(MODELS, ("#257493", "#A14F32"), strict=True):
                model_data = subset.loc[subset.model.eq(model)]
                ax.scatter(
                    model_data[col], model_data.residual, color=color, s=12, alpha=0.63, label=model
                )
            ax.axhline(0, color="#667784", linewidth=0.8)
            ax.set(xlabel=title)
            if j == 0:
                ax.set_ylabel(f"{label}\nResíduo (observado − predito)")
            if i == 0 and j == 1:
                ax.legend(frameon=False, fontsize=8)
        ax = axes[i, 2]
        cluster = stratified_errors(subset, "cluster")
        for j, (model, color) in enumerate(zip(MODELS, ("#257493", "#A14F32"), strict=True)):
            bars = cluster.loc[cluster.model.eq(model)]
            position = bars.cluster + (j - 0.5) * 0.32
            rects = ax.bar(position, bars.mae, 0.31, color=color)
            ax.bar_label(rects, labels=[f"n={n}" for n in bars.n], padding=3, fontsize=7)
        ax.set(
            xticks=sorted(cluster.cluster.unique()),
            xlabel="Cluster da Etapa 4",
            ylabel="MAE (pIC50)",
            ylim=(0, 1.5 * cluster.mae.max()),
        )
    fig.suptitle("Erros de teste por atividade, similaridade e cluster")
    save(fig, figures, "interpretation_errors")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    verify_provenance()
    data = load_data()
    splits = pd.read_csv(SPLITS)
    cv = pd.read_csv(CV)
    with threadpool_limits(limits=1):
        repeats = permutations(data, splits, cv)
    by_fold, importance = summarize_importance(repeats)
    correlations = data.loc[:, [*FEATURES, TARGET]].corr(method="spearman")
    correlations.index.name = "variable"
    prediction = pd.read_csv(PREDICTIONS)
    prediction = prediction.loc[prediction.model.isin(MODELS)]
    expected = splits.loc[splits.partition.eq("test"), ["protocol", "structure_id"]].merge(
        pd.DataFrame({"model": MODELS}), how="cross"
    )
    keys = list(expected.columns)
    paired = expected.merge(
        prediction[keys], on=keys, how="outer", validate="one_to_one", indicator=True
    )
    if not paired["_merge"].eq("both").all():
        raise ValueError("Predições inconsistentes com os testes congelados.")
    annotation = pd.read_csv(CLUSTERS)
    prediction = prediction.merge(
        annotation[["structure_id", "cluster", "violations"]],
        on="structure_id",
        how="left",
        validate="many_to_one",
    )
    if prediction[["cluster", "violations"]].isna().any().any():
        raise ValueError("Predições sem anotação de clusters ou Lipinski.")
    export = {
        "permutation_repeats": repeats,
        "permutation_folds": by_fold,
        "permutation_summary": importance,
        "spearman_supervised": correlations.reset_index(),
        "interpretation_predictions": prediction,
        "interpretation_errors_cluster": stratified_errors(prediction, "cluster"),
        "interpretation_errors_lipinski": stratified_errors(prediction, "violations"),
        "interpretation_errors_activity": error_by_band(prediction, "observed", ERROR_BINS),
        "interpretation_errors_similarity": error_by_band(
            prediction, "max_tanimoto", SIMILARITY_BINS
        ),
    }
    for name, frame in export.items():
        frame.to_csv(TABLES / f"{name}.csv", index=False)
    figures = Path("results/figures")
    figures.mkdir(exist_ok=True)
    plot_importance(importance, correlations, figures)
    plot_errors(prediction, figures)
    summary = {
        "n_supervised": len(data),
        "n_test_predictions_analyzed": len(prediction),
        "n_reconstructed_folds": len(repeats[["protocol", "model", "fold"]].drop_duplicates()),
        "n_permutations_per_descriptor_fold": N_REPEATS,
        "permutation_seed_base": PERMUTATION_SEED,
        "importance_measure": "permuted validation RMSE minus baseline validation RMSE",
        "versions": {
            "python": platform.python_version(),
            **{k: version(k) for k in ("rdkit", "scikit-learn", "numpy", "pandas", "matplotlib")},
        },
        "sha256": {str(p): sha256(p) for p in (QSAR_MANIFEST, SPLITS, CV, PREDICTIONS, CLUSTERS)},
    }
    Path("results/metrics/interpretation_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    logging.getLogger(__name__).info(
        "Importâncias calculadas em %d folds por protocolo e modelo.", cv.fold.nunique()
    )


if __name__ == "__main__":
    main()
