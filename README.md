# Cruzipain QSAR and chemical space analysis

How well do eight 2D molecular descriptors predict experimental IC₅₀ when the test compounds have scaffolds absent from training? This academic project uses Python, RDKit, and scikit-learn to curate ChEMBL activity records for cruzipain (CHEMBL3563) and evaluate that question.

[Final academic report (PDF, in Portuguese)](docs/academic-report.pdf) · [Methods and curation](docs/methodology.md) · [Data and licensing](LICENSING.md)

## Machine learning results

The analysis starts from **1,080 activity records**. It retains **794 unique structures** for chemical space analysis and **427** for supervised learning after reviewing censored, discordant, and ambiguous measurements. The regression target is pIC₅₀, calculated as `9 − log₁₀(IC₅₀ in nM)` for eligible measurements. Assay metadata informs curation and validation, and model inputs are restricted to molecular descriptors.

| Evaluation | Model | Structures evaluated | RMSE ↓ | MAE ↓ | R² ↑ | Median dummy RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Random holdout | Random Forest | 87 | 0.943 | 0.697 | 0.608 | 1.584 |
| Scaffold holdout | SVR | 92 | 1.120 | 0.874 | 0.482 | 1.718 |
| Publication-grouped cross-validation | Ridge | 427 | 1.243 | 0.997 | 0.375 | 1.718 |

The holdout models were selected by mean RMSE across five training folds. The publication-grouped row reports the lowest pooled out-of-fold RMSE among the evaluated models across 55 publications. RMSE and MAE are in pIC₅₀ units. A one-unit absolute error corresponds to a tenfold difference in IC₅₀.

For the **same SVR model family**, test RMSE increased from 0.967 on the random split to 1.120 on the scaffold split. The scaffold split shared zero scaffolds across training and test, compared with 29 in the random split. In the complementary classification task at pIC₅₀ ≥ 6, the cross-validation-selected SVC reached ROC-AUC **0.894** on the random holdout and **0.790** on the scaffold holdout, where it identified 23 of 43 positives.

[Regression cross-validation](results/tables/qsar_cv_summary.csv) · [Regression holdouts](results/tables/qsar_test_metrics.csv) · [Publication-grouped regression](results/tables/qsar_document_metrics.csv) · [Classification](results/tables/tutorial_class_test_metrics.csv)

![Experimental versus predicted pIC50 for the regression models, with random and scaffold holdouts](results/figures/qsar_observed_predicted.png)

## Chemistry and interpretation

- **Curation.** The pipeline preserves stereochemistry, traces source rows to structures, and records the decisions behind supervision eligibility. Censored records remain available for audit. [Curation summary](results/metrics/curation_summary.json)
- **Lipinski and PCA.** Of the 794 structures, 590 meet all four Lipinski thresholds. The first two principal components explain 67.15% of variance in the standardized descriptors. K-means provides an exploratory view of differences in molecular size and flexibility. [Lipinski counts](results/tables/lipinski_counts.csv) · [PCA variance](results/tables/pca_variance.csv) · [PCA cluster plot](results/figures/pca_scores_clusters.png)
- **Limitations.** Assay conditions vary across publications, and requiring comparable point measurements changes which structures enter the models. Reported scores measure performance within this ChEMBL snapshot. Independent assays would be needed to assess transfer beyond it.

## Reproduce the analysis

Run from the repository root with [the pinned Python 3.12 dependencies](requirements.lock). The repository includes the original ChEMBL export, its checksum, and the frozen split assignments.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip check

bash scripts/reproduce.sh
python -m pytest -q
python -m ruff check src tests
```

The pipeline regenerates the full audit trail, curated datasets, figures, and metrics. Run it before pytest because some checks read the generated tables. This repository versions the plots, summaries, and metric tables used in the portfolio. `audit --data-only` verifies the CSV against [references.sha256](references.sha256). The KNIME reference checks require the local course materials or their extracted inventory and skip when those files are absent.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/quiminformatica/` | Auditing, curation, descriptors, PCA, clustering, QSAR, and sensitivity analyses |
| `data/raw/` | Original ChEMBL export |
| `references/` | Frozen QSAR split assignments |
| `results/` | Selected figures, metrics, and summaries |
| `docs/` | Final academic report and data audit notes |
| `tests/` | Tests for chemical preprocessing, analysis, and model validation |

Project by **Davi Yuuhei Momoeda**, Instituto de Química de São Carlos, Universidade de São Paulo. The project code is provided for portfolio review with all rights reserved. [Code and ChEMBL data terms](LICENSING.md)
