"""Etapa 3: descritores 2D, Lipinski e comparação da seleção biológica."""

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
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import hypergeom, spearmanr

from quiminformatica.audit import number, sha256

STRUCTURAL = Path("data/processed/structural.csv")
SUPERVISED = Path("data/processed/supervised.csv")
TRACE = Path("results/tables/curation_trace.csv")
DESCRIPTORS = (
    "SlogP",
    "TPSA",
    "ExactMW",
    "NumRotatableBonds",
    "NumHBD",
    "NumHBA",
    "NumAromaticRings",
    "FractionCSP3",
    "MolWt",
)
LIMITS = {"MolWt": 500, "SlogP": 5, "NumHBD": 5, "NumHBA": 10}
COMPARISONS = {"MolWt": "Molecular Weight", "SlogP": "AlogP", "violations": "#RO5 Violations"}


def calculate(mol: Chem.Mol) -> dict:
    return {
        "SlogP": Crippen.MolLogP(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol, includeSandP=False),
        "ExactMW": Descriptors.ExactMolWt(mol),
        "NumRotatableBonds": rdMolDescriptors.CalcNumRotatableBonds(
            mol, rdMolDescriptors.NumRotatableBondsOptions.Strict
        ),
        "NumHBD": rdMolDescriptors.CalcNumHBD(mol),
        "NumHBA": rdMolDescriptors.CalcNumHBA(mol),
        "NumAromaticRings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "FractionCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
        "MolWt": Descriptors.MolWt(mol),
    }


def lipinski(values: dict) -> dict:
    if not all(np.isfinite(values[key]) for key in LIMITS):
        raise ValueError("Os quatro descritores de Lipinski devem ser finitos.")
    flags = {f"violation_{key}": values[key] > limit for key, limit in LIMITS.items()}
    violations = sum(flags.values())
    return {
        **flags,
        "violations": violations,
        "strict_pass": violations == 0,
        "up_to_one_pass": violations <= 1,
    }


def characterize(structural: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    properties, sensitivity = [], []
    for row in structural.itertuples(index=False):
        mol = Chem.MolFromSmiles(row.curated_smiles)
        if mol is None:
            raise ValueError(f"Estrutura curada inválida: {row.structure_id}")
        values = calculate(mol)
        flags = lipinski(values)
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or ""
        except RuntimeError as error:
            raise RuntimeError(
                f"Falha de Bemis–Murcko para {row.structure_id} com RDKit "
                f"{version('rdkit')}. A execução foi verificada com RDKit 2026.9.1."
            ) from error
        properties.append(
            {"structure_id": row.structure_id, **values, **flags, "scaffold": scaffold}
        )
        fragments = Chem.GetMolFrags(mol, asMols=True)
        if len(fragments) > 1:
            ordered = sorted(fragments, key=lambda f: (-f.GetNumHeavyAtoms(), Chem.MolToSmiles(f)))
            fragment = ordered[0]
            alternative = calculate(fragment)
            alternative_flags = lipinski(alternative)
            sensitivity.append(
                {
                    "structure_id": row.structure_id,
                    "whole_smiles": row.curated_smiles,
                    "scenario_smiles": Chem.MolToSmiles(fragment),
                    "largest_fragment_ties": sum(
                        f.GetNumHeavyAtoms() == fragment.GetNumHeavyAtoms() for f in fragments
                    ),
                    **{f"whole_{k}": v for k, v in (values | flags).items()},
                    **{f"scenario_{k}": v for k, v in (alternative | alternative_flags).items()},
                    **{f"delta_{k}": alternative[k] - v for k, v in values.items()},
                }
            )
    fields = [
        *DESCRIPTORS,
        *(f"violation_{key}" for key in LIMITS),
        "violations",
        "strict_pass",
        "up_to_one_pass",
    ]
    columns = [
        "structure_id",
        "whole_smiles",
        "scenario_smiles",
        "largest_fragment_ties",
        *(f"whole_{k}" for k in fields),
        *(f"scenario_{k}" for k in fields),
        *(f"delta_{k}" for k in DESCRIPTORS),
    ]
    return structural.merge(pd.DataFrame(properties), validate="one_to_one"), pd.DataFrame(
        sensitivity, columns=columns
    )


def selection_profile(properties, supervised, trace):
    exact = trace.dropna(subset=["exact_pIC50"])
    # Mesma estatística descritiva nas duas populações, sem produzir novos alvos.
    ambiguous = exact.structure_qsar_decision.isin(
        ["possible_scale_reexpression", "conflicting_censored_bound", "unverified_dose_response"]
    )
    comparable = exact.loc[~exact.scale_conflict & ~exact.identical_copy & ~ambiguous]
    activity = comparable.groupby("structure_id").exact_pIC50.agg(
        screening_median="median", screening_min="min", screening_max="max"
    )
    selection = properties[["structure_id", "scaffold"]].join(activity, on="structure_id")
    selection["included"] = selection.structure_id.isin(supervised.structure_id)
    selection["has_exact"] = selection.structure_id.isin(exact.structure_id)
    selection["decision"] = selection.structure_id.map(
        trace.groupby("structure_id").structure_qsar_decision.first()
    )
    selection["scale_conflict"] = selection.structure_id.isin(
        exact.loc[exact.scale_conflict, "structure_id"]
    )
    profiles = []
    for label, comparison in [
        ("all", selection),
        ("with_exact", selection.loc[selection.has_exact]),
    ]:
        cyclic_counts = comparison.loc[comparison.scaffold.ne("")].groupby("included").size()
        rarefaction_n = int(cyclic_counts.min()) if len(cyclic_counts) == 2 else 0
        shared = set(comparison.loc[comparison.included, "scaffold"]) & set(
            comparison.loc[~comparison.included, "scaffold"]
        )
        shared.discard("")
        for included, group in comparison.groupby("included"):
            frequencies = group.loc[group.scaffold.ne(""), "scaffold"].value_counts()
            n_cyclic = int(frequencies.sum())
            expected = (
                float(hypergeom.sf(0, n_cyclic, frequencies, rarefaction_n).sum())
                if rarefaction_n
                else None
            )
            profiles.append(
                {
                    "population": label,
                    "included": bool(included),
                    "n_structures": len(group),
                    "n_acyclic": len(group) - n_cyclic,
                    "n_scaffolds": len(frequencies),
                    "n_shared_scaffolds": len(shared),
                    "n_exclusive_scaffolds": len(frequencies) - len(shared),
                    "rarefaction_n_cyclic": rarefaction_n,
                    "expected_scaffold_richness": expected,
                    **group.screening_median.describe().to_dict(),
                }
            )
    return selection, pd.DataFrame(profiles)


def chembl_comparison(properties, trace):
    tables = []
    for key, field in COMPARISONS.items():
        source = trace.assign(reference=number(trace[field])).groupby("structure_id").reference
        entries = source.agg(n_reported="count", n_distinct="nunique", reference="first")
        entries.reference = entries.reference.where(entries.n_distinct.eq(1))
        frame = (
            properties.set_index("structure_id")[[key]].rename(columns={key: "rdkit"}).join(entries)
        )
        frame["delta"] = frame.rdkit - frame.reference
        frame["property"] = key
        frame["source_field"] = field
        tables.append(frame.reset_index())
    return pd.concat(tables, ignore_index=True)


def plot_results(properties, paired, selection, counts, out: Path):
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "savefig.facecolor": "white",
        }
    )
    blue, orange = "#236281", "#A9502A"
    labels = {
        "TPSA": "TPSA (Å²)",
        "MolWt": "MolWt (Da)",
        "ExactMW": "ExactMW (Da)",
        "SlogP": "SlogP",
        "NumRotatableBonds": "Ligações rotáveis",
        "NumHBD": "Doadores de H",
        "NumHBA": "Aceitadores de H",
        "NumAromaticRings": "Anéis aromáticos",
        "FractionCSP3": "Fração de C sp³",
    }

    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(10, 8), layout="constrained")
    fig.suptitle(f"Distribuição dos descritores · {len(properties)} estruturas")
    for ax, key in zip(axes.flat, DESCRIPTORS, strict=True):
        series = properties[key]
        if key.startswith("Num"):
            ax.bar(
                series.value_counts().sort_index().index,
                series.value_counts().sort_index(),
                color=blue,
            )
        else:
            ax.hist(series, bins=24, color=blue)
        if key in LIMITS:
            ax.axvline(
                LIMITS[key], color=orange, linestyle="--", lw=1.3, label="Limiar de Lipinski"
            )
            ax.legend(loc="best", fontsize=7)
        ax.set(xlabel=labels[key], ylabel="Estruturas")
    save(fig, "descriptor_distributions")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    bars = axes[0].bar(counts.index, counts, color=blue)
    axes[0].bar_label(bars, padding=2)
    axes[0].set(
        xticks=range(5),
        xlabel="Violações de Lipinski",
        ylabel="Estruturas",
        ylim=(0, counts.max() * 1.15),
        title=f"Conjunto estrutural (n={len(properties)})",
    )
    data = [paired.loc[paired.violations.eq(k), "pIC50_median"] for k in range(5)]
    present = [k for k, group in enumerate(data) if len(group)]
    axes[1].boxplot([data[k] for k in present], positions=present, manage_ticks=False)
    axes[1].set(
        xticks=range(5),
        xticklabels=[f"{i}\n(n={len(group)})" for i, group in enumerate(data)],
        xlabel="Violações de Lipinski",
        ylabel="pIC50",
        title=f"Conjunto supervisionado (n={len(paired)})",
    )
    save(fig, "lipinski_activity")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for included, color, label in [(True, blue, "Incluídas"), (False, orange, "Retidas")]:
        values = (
            selection.loc[selection.included.eq(included), "screening_median"]
            .dropna()
            .sort_values()
        )
        ax.ecdf(values, color=color, label=f"{label} (n={len(values)})")
    ax.set(
        xlabel="Mediana descritiva de pIC50 por estrutura",
        ylabel="Fração acumulada",
        title="Atividade antes da seleção por comparabilidade",
    )
    ax.legend()
    save(fig, "curation_selection_pic50")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    structural = pd.read_csv(STRUCTURAL)
    supervised = pd.read_csv(SUPERVISED)
    trace = pd.read_csv(TRACE, dtype={"structure_id": str})
    if not set(supervised.structure_id) <= set(structural.structure_id):
        raise ValueError("O supervisionado deve ser um subconjunto estrutural.")
    properties, sensitivity = characterize(structural)
    paired = supervised.rename(columns={"source_row_ids": "activity_source_row_ids"}).merge(
        properties.drop(columns="curated_smiles").rename(
            columns={"source_row_ids": "structure_source_row_ids"}
        ),
        on="structure_id",
        validate="one_to_one",
    )
    selection, profiles = selection_profile(properties, supervised, trace)
    comparison = chembl_comparison(properties, trace)
    counts = properties.violations.value_counts().reindex(range(5), fill_value=0).sort_index()
    counts.index.name = "violations"
    criterion = pd.DataFrame(
        {
            "threshold": pd.Series(LIMITS),
            "n_violations": {k: int(properties[f"violation_{k}"].sum()) for k in LIMITS},
        }
    )
    criterion["fraction"] = criterion.n_violations / len(properties)
    grouped_activity = paired.groupby("violations").pIC50_median.describe().reindex(range(5))
    grouped_activity["count"] = grouped_activity["count"].fillna(0).astype(int)
    columns = list(DESCRIPTORS)
    rho = spearmanr(paired.violations, paired.pIC50_median).statistic
    tables, metrics, figures = (Path("results") / name for name in ("tables", "metrics", "figures"))
    for directory in (tables, metrics, figures):
        directory.mkdir(parents=True, exist_ok=True)
    exports = {
        "descriptor_properties": (properties.drop(columns="scaffold"), False),
        "descriptor_supervised": (paired.drop(columns="scaffold"), False),
        "descriptor_statistics": (properties[columns].describe().T, True),
        "descriptor_pearson": (properties[columns].corr(), True),
        "descriptor_spearman": (properties[columns].corr(method="spearman"), True),
        "lipinski_counts": (counts.rename("n_structures"), True),
        "lipinski_criteria": (criterion, True),
        "lipinski_pic50": (grouped_activity, True),
        "multifragment_sensitivity": (sensitivity, False),
        "descriptor_chembl_comparison": (comparison, False),
        "selection_bias_structures": (selection, False),
        "selection_bias_summary": (profiles, False),
    }
    for name, (frame, index) in exports.items():
        frame.to_csv(tables / f"{name}.csv", index=index)
    plot_results(properties, paired, selection, counts, figures)
    result = {
        "structural_n": len(properties),
        "supervised_n": len(paired),
        "descriptor_missing_values": int(properties[columns].isna().sum().sum()),
        "strict_pass": int(properties.strict_pass.sum()),
        "up_to_one_pass": int(properties.up_to_one_pass.sum()),
        "supervised_strict_pass": int(paired.strict_pass.sum()),
        "supervised_up_to_one_pass": int(paired.up_to_one_pass.sum()),
        "spearman_violations_pic50": float(rho) if np.isfinite(rho) else None,
        "multifragment_n": len(sensitivity),
        "fragment_scenario_changes": {
            k: int(sensitivity[f"whole_{k}"].ne(sensitivity[f"scenario_{k}"]).sum())
            for k in ("violations", "strict_pass", "up_to_one_pass")
        },
        "source_sha256": {str(p): sha256(p) for p in (STRUCTURAL, SUPERVISED, TRACE)},
        "versions": {
            "python": platform.python_version(),
            **{k: version(k) for k in ("rdkit", "numpy", "pandas", "scipy", "matplotlib")},
        },
        "parameters": {
            "lipinski_thresholds": LIMITS,
            "rotatable_bonds": "Strict",
            "tpsa_include_sulfur_and_phosphorus": False,
            "murcko_include_chirality": False,
            "fragment_scenario": "largest by heavy atoms; ties by canonical isomeric SMILES",
        },
    }
    (metrics / "descriptor_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    logging.getLogger(__name__).info("Descritores calculados para %d estruturas.", len(properties))


if __name__ == "__main__":
    main()
