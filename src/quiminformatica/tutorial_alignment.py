"""Etapa 6B: gráficos da PCA existente e classificação com divisões congeladas."""
"classificacao roc circulo correlacao, biplot"

import json
import logging
import platform
from importlib.metadata import version
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from quiminformatica.audit import sha256
from quiminformatica.interpretability import save, validation_masks
from quiminformatica.modeling import (
    FEATURES,
    N_FOLDS,
    PROTOCOLS,
    SEED,
    SPLITS,
    TABLES,
    TARGET,
    load_data,
)

THRESHOLD = 6.0
PCA_INPUTS = [TABLES / f"pca_{key}.csv" for key in ("scores", "weights", "loadings", "variance")]
QSAR = Path("results/metrics/qsar_summary.json")
COLORS = ["#687781", "#20728C", "#AE5530", "#624586"]


def classifiers():
    return {
        "Dummy": Pipeline([("classifier", DummyClassifier(strategy="prior"))]),
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(C=1.0)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=2,
                        max_features="sqrt",
                        random_state=SEED,
                        n_jobs=1,
                    ),
                )
            ]
        ),
        "SVC": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", SVC(C=10.0, kernel="rbf", gamma="scale")),
            ]
        ),
    }


def validate_classes(data, splits):
    labels = data.active
    if set(splits.protocol) != set(PROTOCOLS):
        raise ValueError("O manifesto precisa conter os dois protocolos.")
    rows = [
        {
            "protocol": "all",
            "partition": "all",
            "fold": 0,
            "n_less_active": int(labels.eq(0).sum()),
            "n_active": int(labels.eq(1).sum()),
        }
    ]
    for protocol, part in splits.groupby("protocol", sort=False):
        if (
            not part.structure_id.is_unique
            or set(part.structure_id) != set(data.structure_id)
            or set(part.cv_validation_fold) != set(range(N_FOLDS + 1))
        ):
            raise ValueError(f"Divisão incompleta em {protocol}.")
        all_train = (
            part.set_index("structure_id")
            .cv_validation_fold.reindex(data.structure_id)
            .gt(0)
            .to_numpy()
        )
        subsets = [("train", 0, all_train), ("test", 0, ~all_train)]
        for fold in range(1, N_FOLDS + 1):
            fit, validation = validation_masks(data, part, fold)
            subsets.extend([("cv_train", fold, fit), ("cv_validation", fold, validation)])
        for partition, fold, mask in subsets:
            count = labels.loc[mask].value_counts().reindex([0, 1], fill_value=0)
            if count.min() == 0:
                raise ValueError(f"Falta uma classe em {protocol}, {partition}, fold {fold}.")
            rows.append(
                {
                    "protocol": protocol,
                    "partition": partition,
                    "fold": fold,
                    "n_less_active": int(count[0]),
                    "n_active": int(count[1]),
                }
            )
    return pd.DataFrame(rows)


def continuous_score(model, x):
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    return model.predict_proba(x)[:, 1]


def classification_metrics(observed, predicted, values):
    tn, fp, fn, tp = confusion_matrix(observed, predicted, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(observed, values),
        "average_precision": average_precision_score(observed, values),
        "balanced_accuracy": balanced_accuracy_score(observed, predicted),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "precision": precision_score(observed, predicted, zero_division=0),
        "f1": f1_score(observed, predicted, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def validation_scores(data, splits):
    x, y = data.loc[:, FEATURES], data.active
    rows = []
    for protocol, part in splits.groupby("protocol", sort=False):
        for fold in range(1, N_FOLDS + 1):
            fit, val = validation_masks(data, part, fold)
            for name, model in classifiers().items():
                model.fit(x.loc[fit], y.loc[fit])
                rows.append(
                    {
                        "protocol": protocol,
                        "model": name,
                        "fold": fold,
                        **classification_metrics(
                            y.loc[val],
                            model.predict(x.loc[val]),
                            continuous_score(model, x.loc[val]),
                        ),
                    }
                )
    return pd.DataFrame(rows)


def summarize_validation(cv):
    columns = [
        "roc_auc",
        "average_precision",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "precision",
        "f1",
    ]
    summary = cv.groupby(["protocol", "model"])[columns].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    return summary.reset_index().sort_values(
        ["protocol", "roc_auc_mean", "average_precision_mean", "model"],
        ascending=[True, False, False, True],
    )


def descriptor_direction(train_values, y):
    auc = roc_auc_score(y, train_values)
    return (1 if auc >= 0.5 else -1), auc


def evaluate_test(data, splits):
    x, y = data.loc[:, FEATURES], data.active
    metrics, predictions, descriptor_metrics, univariate = [], [], [], []
    for protocol, part in splits.groupby("protocol", sort=False):
        fit = (
            part.set_index("structure_id")
            .partition.reindex(data.structure_id)
            .eq("train")
            .to_numpy()
        )
        test = ~fit
        observed = y.loc[test]
        base = data.loc[test, ["structure_id", TARGET, "active"]].assign(protocol=protocol)
        for name, model in classifiers().items():
            model.fit(x.loc[fit], y.loc[fit])
            values = continuous_score(model, x.loc[test])
            pred = model.predict(x.loc[test])
            metrics.append(
                {
                    "protocol": protocol,
                    "model": name,
                    "n_test": int(test.sum()),
                    **classification_metrics(observed, pred, values),
                }
            )
            predictions.append(base.assign(model=name, score=values, predicted=pred))
        for key in FEATURES:
            direction, unsigned_train_auc = descriptor_direction(x.loc[fit, key], y.loc[fit])
            values = direction * x.loc[test, key]
            descriptor_metrics.append(
                {
                    "protocol": protocol,
                    "descriptor": key,
                    "direction": direction,
                    "training_auc_increasing": unsigned_train_auc,
                    "test_roc_auc": roc_auc_score(observed, values),
                    "test_average_precision": average_precision_score(observed, values),
                }
            )
            univariate.append(base.assign(descriptor=key, score=values))
    return (
        pd.DataFrame(metrics),
        pd.concat(predictions, ignore_index=True),
        pd.DataFrame(descriptor_metrics),
        pd.concat(univariate, ignore_index=True),
    )


def curve_points(predictions, key):
    roc_rows, pr_rows = [], []
    for (protocol, item), group in predictions.groupby(["protocol", key], sort=False):
        fpr, tpr, _ = roc_curve(group.active, group.score, drop_intermediate=False)
        precision, recall, _ = precision_recall_curve(group.active, group.score)
        roc_rows.append(pd.DataFrame({"protocol": protocol, key: item, "fpr": fpr, "tpr": tpr}))
        pr_rows.append(
            pd.DataFrame(
                {"protocol": protocol, key: item, "recall": recall, "precision": precision}
            )
        )
    return pd.concat(roc_rows, ignore_index=True), pd.concat(pr_rows, ignore_index=True)


def biplot_coordinates(scores, weights, variance):
    axes = ["PC1", "PC2"]
    sd = np.sqrt(variance.set_index("component").loc[axes, "eigenvalue"])
    return scores.loc[:, axes].div(sd), weights.loc[:, axes].mul(sd)


def pca_figures(figures):
    scores, weights, loadings, variance = [pd.read_csv(path) for path in PCA_INPUTS]
    vectors = loadings.set_index("descriptor").loc[list(FEATURES), ["PC1", "PC2"]]
    scaled, biplot = biplot_coordinates(scores, weights.set_index("descriptor"), variance)
    labels = {
        "NumRotatableBonds": "Ligações rotáveis",
        "NumAromaticRings": "Anéis aromáticos",
        "NumHBD": "HBD",
        "NumHBA": "HBA",
        "FractionCSP3": "Fração C sp³",
    }
    axis_variance = variance.set_index("component").explained_ratio * 100

    def draw(ax, coordinates, label_lane=False):
        ordered = coordinates.PC2.sort_values().index
        label_positions = dict(zip(ordered, np.linspace(-1.05, 1.05, len(ordered)), strict=True))
        for name, row in coordinates.iterrows():
            x, y = row.PC1, row.PC2
            key = labels.get(name, name)
            ax.annotate(
                "",
                xy=(x, y),
                xytext=(0, 0),
                arrowprops={"arrowstyle": "->", "color": "#A34C30", "lw": 1.45},
            )
            if label_lane:
                ax.annotate(
                    key,
                    (x, y),
                    xytext=(2.25, label_positions[name]),
                    color="#693623",
                    fontsize=8,
                    va="center",
                    zorder=5,
                    arrowprops={"arrowstyle": "-", "color": "#AB8C80", "lw": 0.65},
                    bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 0.4},
                )
            else:
                ax.annotate(
                    key,
                    (x, y),
                    xytext=(4, 6) if y >= 0 else (4, -8),
                    textcoords="offset points",
                    color="#693623",
                    fontsize=8,
                    va="center",
                )
        ax.axhline(0, color="#A4ADB2", lw=0.7, zorder=0)
        ax.axvline(0, color="#A4ADB2", lw=0.7, zorder=0)
        ax.set(
            xlabel=f"PC1 ({axis_variance['PC1']:.1f}%)", ylabel=f"PC2 ({axis_variance['PC2']:.1f}%)"
        )
        ax.set_aspect("equal", adjustable="box")

    fig, ax = plt.subplots(figsize=(6, 5.8), layout="constrained")
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="#8D9BA2", linewidth=0.9))
    draw(ax, vectors)
    ax.set(
        xlim=(-1.14, 1.2), ylim=(-1.14, 1.14), title="Círculo de correlações dos descritores DESC8"
    )
    save(fig, figures, "tutorial_pca_correlation_circle")

    fig, ax = plt.subplots(figsize=(7, 5.8), layout="constrained")
    ax.scatter(scaled.PC1, scaled.PC2, color="#287595", s=12, alpha=0.35)
    draw(ax, biplot, label_lane=True)
    ax.set(title=f"Biplot da PCA · {len(scores)} estruturas")
    save(fig, figures, "tutorial_pca_biplot")
    return scores[["structure_id"]].join(scaled), biplot.rename_axis("descriptor").reset_index()


def classification_figures(roc, pr, metrics, individual_roc, individual_metrics, counts, figures):
    models = list(classifiers())
    for points, kind in [(roc, "roc"), (pr, "pr")]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
        for protocol, ax in zip(PROTOCOLS, axes, strict=True):
            test = counts.loc[counts.protocol.eq(protocol) & counts.partition.eq("test")].iloc[0]
            prevalence = test.n_active / (test.n_active + test.n_less_active)
            for model, color in zip(models, COLORS, strict=True):
                cut = points.loc[points.protocol.eq(protocol) & points.model.eq(model)]
                row = metrics.loc[metrics.protocol.eq(protocol) & metrics.model.eq(model)].iloc[0]
                if kind == "roc":
                    ax.plot(cut.fpr, cut.tpr, color=color, label=f"{model} · {row.roc_auc:.3f}")
                else:
                    ax.step(
                        cut.recall,
                        cut.precision,
                        where="post",
                        color=color,
                        label=f"{model} · {row.average_precision:.3f}",
                    )
            if kind == "roc":
                ax.plot([0, 1], [0, 1], color="#A0A8AB", linestyle="--", lw=0.8)
                ax.set(xlabel="Taxa de falsos positivos", ylabel="Sensibilidade")
            else:
                ax.axhline(prevalence, color="#A0A8AB", linestyle="--", lw=0.8)
                ax.set(xlabel="Sensibilidade", ylabel="Precisão")
            ax.set(
                xlim=(0, 1),
                ylim=(0, 1.04),
                title="Aleatória" if protocol == "random" else "Bemis–Murcko",
            )
            ax.legend(
                frameon=False, fontsize=8, loc="lower left" if kind == "pr" else "lower right"
            )
        fig.suptitle(
            "ROC dos classificadores no teste"
            if kind == "roc"
            else "Precisão–recall dos classificadores no teste"
        )
        save(fig, figures, f"tutorial_classification_{kind}")

    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.6), layout="constrained")
    for (i, protocol), (j, model) in product(enumerate(PROTOCOLS), enumerate(models)):
        ax = axes[i, j]
        row = metrics.loc[metrics.protocol.eq(protocol) & metrics.model.eq(model)].iloc[0]
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=metrics[["tn", "fp", "fn", "tp"]].max().max())
        for r, c in np.ndindex(matrix.shape):
            ax.text(
                c,
                r,
                str(matrix[r, c]),
                ha="center",
                va="center",
                color="white" if matrix[r, c] >= 34 else "#152430",
            )
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Menos ativa", "Ativa"],
            yticklabels=["Menos ativa", "Ativa"] if j == 0 else [],
            title=model if i == 0 else "",
        )
        if j == 0:
            ax.set_ylabel("Aleatória\nObservada" if i == 0 else "Bemis–Murcko\nObservada")
    fig.supxlabel("Classe predita")
    fig.suptitle("Matrizes de confusão no teste")
    save(fig, figures, "tutorial_classification_confusion")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for protocol, ax in zip(PROTOCOLS, axes, strict=True):
        selection = individual_metrics.loc[individual_metrics.protocol.eq(protocol)]
        for index, row in enumerate(
            selection.sort_values("test_roc_auc", ascending=False).itertuples()
        ):
            cut = individual_roc.loc[
                individual_roc.protocol.eq(protocol) & individual_roc.descriptor.eq(row.descriptor)
            ]
            ax.plot(
                cut.fpr,
                cut.tpr,
                color=plt.get_cmap("tab10")(index),
                lw=1.1,
                label=f"{row.descriptor} · {row.test_roc_auc:.3f}",
            )
        ax.plot([0, 1], [0, 1], color="#7C888C", linestyle="--", lw=0.8)
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1.04),
            xlabel="Taxa de falsos positivos",
            ylabel="Sensibilidade",
            title="Aleatória" if protocol == "random" else "Bemis–Murcko",
        )
        ax.legend(fontsize=7, frameon=True, loc="lower right")
    fig.suptitle("ROC dos descritores isolados · direção definida no treino")
    save(fig, figures, "tutorial_univariate_roc")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    provenance = json.loads(QSAR.read_text())
    if any(sha256(Path(p)) != digest for p, digest in provenance["sha256"].items()):
        raise ValueError("As entradas do QSAR ou a divisão congelada mudaram.")
    data = load_data()
    data["active"] = data[TARGET].ge(THRESHOLD).astype(int)
    splits = pd.read_csv(SPLITS)
    counts = validate_classes(data, splits)
    with threadpool_limits(limits=1):
        cv = validation_scores(data, splits)
        summary = summarize_validation(cv)
        selected = summary.groupby("protocol", sort=False).first().model.to_dict()
        metrics, predictions, individual, individual_pred = evaluate_test(data, splits)
    metrics["selected_by_cv"] = [
        selected[row.protocol] == row.model for row in metrics.itertuples()
    ]
    roc, pr = curve_points(predictions, "model")
    individual_roc, _ = curve_points(individual_pred, "descriptor")
    figures = Path("results/figures")
    figures.mkdir(exist_ok=True)
    pca_scores, pca_vectors = pca_figures(figures)
    classification_figures(roc, pr, metrics, individual_roc, individual, counts, figures)
    for name, table in {
        "class_counts": counts,
        "class_cv_folds": cv,
        "class_cv_summary": summary,
        "class_test_metrics": metrics,
        "class_predictions": predictions,
        "class_roc": roc,
        "class_pr": pr,
        "descriptor_test_metrics": individual,
        "descriptor_test_scores": individual_pred,
        "descriptor_roc": individual_roc,
        "biplot_scores": pca_scores,
        "biplot_vectors": pca_vectors,
    }.items():
        table.to_csv(TABLES / f"tutorial_{name}.csv", index=False)
    manifest = {
        "threshold_pIC50": THRESHOLD,
        "features": list(FEATURES),
        "n_structures": len(data),
        "chosen_models": selected,
        "selection": ["mean_cv_roc_auc", "mean_cv_average_precision", "model_name"],
        "model_parameters": {
            name: {step: estimator.get_params() for step, estimator in model.steps}
            for name, model in classifiers().items()
        },
        "input_hashes": {str(p): sha256(p) for p in [QSAR, SPLITS, *PCA_INPUTS]},
        "versions": {
            "python": platform.python_version(),
            **{k: version(k) for k in ("rdkit", "scikit-learn", "numpy", "pandas", "matplotlib")},
        },
    }
    Path("results/metrics/tutorial_alignment.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    logging.getLogger(__name__).info(
        "Etapa 6B concluída para %d estruturas supervisionadas.", len(data)
    )


if __name__ == "__main__":
    main()
