"""Auditoria descritiva de IC50. Executar na raiz do projeto."""

import argparse
import csv
import hashlib
import json
import logging
import math
import platform
from collections import Counter
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from quiminformatica.workflow import workflow_inventory

SOURCE = Path("data/raw/CHEMBL3563IC50 - CHEMBL3563IC50.csv")
WORKFLOW = Path("references/CheminfoGRAD.knwf")
REQUIREMENTS = Path("references/informacoes-do-trabalho.txt")
MOL, SMILES = "Molecule ChEMBL ID", "Smiles"
ASSAY, DOC = "Assay ChEMBL ID", "Document ChEMBL ID"
SCHEMA = [
    "Molecule ChEMBL ID",
    "Molecule Name",
    "Molecule Max Phase",
    "Molecular Weight",
    "#RO5 Violations",
    "AlogP",
    "Compound Key",
    "Smiles",
    "Standard Type",
    "Standard Relation",
    "Standard Value",
    "Standard Units",
    "pChEMBL Value",
    "Data Validity Comment",
    "Comment",
    "Uo Units",
    "Ligand Efficiency BEI",
    "Ligand Efficiency LE",
    "Ligand Efficiency LLE",
    "Ligand Efficiency SEI",
    "Potential Duplicate",
    "Assay ChEMBL ID",
    "Assay Description",
    "Assay Type",
    "BAO Format ID",
    "BAO Label",
    "Assay Organism",
    "Assay Tissue ChEMBL ID",
    "Assay Tissue Name",
    "Assay Cell Type",
    "Assay Subcellular Fraction",
    "Assay Parameters",
    "Assay Variant Accession",
    "Assay Variant Mutation",
    "Target ChEMBL ID",
    "Target Name",
    "Target Organism",
    "Target Type",
    "Document ChEMBL ID",
    "Source ID",
    "Source Name",
    "Document Journal",
    "Document Year",
    "Cell ChEMBL ID",
    "Properties",
    "Action Type",
    "Standard Text Value",
    "Value",
    "Modality",
]
NUMERIC = {
    "Molecule Max Phase",
    "Molecular Weight",
    "#RO5 Violations",
    "AlogP",
    "Standard Value",
    "pChEMBL Value",
    "Ligand Efficiency BEI",
    "Ligand Efficiency LE",
    "Ligand Efficiency LLE",
    "Ligand Efficiency SEI",
    "Potential Duplicate",
    "Document Year",
    "Value",
}
MISSING = {"", "None"}
RELATIONS = {r + "'": r for r in ("=", ">", ">>", "<")}
CONTEXT = [
    MOL,
    "Compound Key",
    SMILES,
    ASSAY,
    DOC,
    "Document Year",
    "Assay Description",
    "Properties",
    "Standard Relation",
    "Standard Value",
    "Standard Units",
    "Value",
    "pChEMBL Value",
    "Potential Duplicate",
    "Data Validity Comment",
]


def read_raw(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        columns = next(reader, [])
        if sorted(columns) != sorted(SCHEMA):
            raise ValueError("Cabeçalho incompatível com o esquema do CSV fornecido.")
        records = []
        for i, values in enumerate(reader, 1):
            if len(values) != len(columns):
                raise ValueError(f"Registro {i} com {len(values)} campos.")
            records.append(values)
    if not records:
        raise ValueError("CSV sem registros.")
    return pd.DataFrame(records, columns=columns)


def normalize_relation(value: str) -> str:
    token = value.strip()
    return RELATIONS.get(token, token)


@lru_cache(maxsize=8192)
def inspect_smiles(smiles: str) -> tuple[str | None, int | None]:
    if smiles.strip() in MISSING:
        return None, None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        return None, None
    return Chem.MolToSmiles(mol, isomericSmiles=True), len(Chem.GetMolFrags(mol))


def number(series: pd.Series) -> pd.Series:
    parsed = pd.to_numeric(series, errors="coerce").astype(float)
    return parsed.where(np.isfinite(parsed))


def activity_state(row: pd.Series) -> str:
    if row["Standard Type"] != "IC50":
        return "other_endpoint"
    relation = row["relation"]
    if relation in MISSING:
        return "missing_relation"
    if relation in {"<", ">", ">>", ">=", "<=", "<<"}:
        return "censored"
    if relation != "=":
        return "unknown_relation"
    if row["Standard Units"] != "nM":
        return "exact_other_or_missing_unit"
    if pd.isna(row["value_numeric"]) or row["value_numeric"] <= 0:
        return "exact_invalid_value"
    return "exact_positive_nM"


def frequencies(series: pd.Series) -> dict:
    return {str(k): int(v) for k, v in series.value_counts(dropna=False).items()}


def distinct(series: pd.Series) -> int:
    return int(series[~series.isin(MISSING)].nunique())


def audit(raw: pd.DataFrame, tolerance: float = 0.05, span: float = 1.0):
    if not math.isfinite(tolerance) or tolerance < 0 or not math.isfinite(span) or span <= 0:
        raise ValueError("Tolerância deve ser finita e >= 0, e amplitude finita e > 0.")
    rows = raw.copy()
    rows.insert(0, "source_row_id", range(1, len(rows) + 1))
    quality = []
    reasons = [[] for _ in range(len(rows))]

    def flag(mask: pd.Series, label: str):
        for i in np.flatnonzero(mask.fillna(False).to_numpy(dtype=bool)):
            reasons[i].append(label)

    for col, series in raw.items():
        missing = series.isin(MISSING)
        bad_type = (
            (~missing & number(series).isna())
            if col in NUMERIC
            else pd.Series(False, index=raw.index)
        )
        if col in ("Document Year", "#RO5 Violations"):
            bad_type |= ~missing & number(series).mod(1).ne(0)
        if col == "Potential Duplicate":
            bad_type |= ~missing & ~series.isin(["0", "1"])
        flag(bad_type, f"invalid_type:{col}")
        quality.append(
            {
                "column": col,
                "expected": "numeric" if col in NUMERIC else "text",
                "total": len(raw),
                "empty": int(series.eq("").sum()),
                "literal_None": int(series.eq("None").sum()),
                "present": int((~missing).sum()),
                "distinct_present": distinct(series),
                "invalid_present": int(bad_type.sum()),
            }
        )

    rows["relation"] = raw["Standard Relation"].map(normalize_relation)
    rows["value_numeric"] = number(raw["Standard Value"])
    rows["activity_state"] = rows.apply(activity_state, axis=1)
    # Chiyanzu et al., tabela 1, composto 2b (DOI 10.1016/S0960-894X(03)00756-X).
    interval = (
        rows[DOC].eq("CHEMBL1145878") & rows[ASSAY].eq("CHEMBL812107")
        & rows[MOL].eq("CHEMBL119345") & rows["Compound Key"].eq("2b")
        & rows.activity_state.eq("exact_positive_nM") & rows.value_numeric.eq(50000)
    )
    rows.loc[interval, "activity_state"] = "reported_interval"
    rows["interval_lower_nM"] = np.where(interval, 20000.0, np.nan)
    rows["interval_upper_nM"] = np.where(interval, 50000.0, np.nan)
    exact = rows.activity_state.eq("exact_positive_nM")
    rows["pIC50"] = 9.0 - np.log10(rows.value_numeric.where(exact))
    rows["pchembl_minus_pIC50"] = number(raw["pChEMBL Value"]) - rows.pIC50
    # Permitir a igualdade no limiar apesar do arredondamento do ponto flutuante.
    delta = rows.pchembl_minus_pIC50.abs()
    mismatch = delta.gt(tolerance) & ~np.isclose(delta, tolerance, rtol=0, atol=1e-12)
    structures = pd.DataFrame(
        [inspect_smiles(s) for s in raw[SMILES]],
        index=raw.index,
        columns=["canonical_isomeric", "fragment_count"],
    )
    rows = rows.join(structures)
    rows["fragment_count"] = rows.fragment_count.astype("Int64")
    rows["identical_raw_row"] = raw.duplicated(keep=False)
    counts = rows.groupby("canonical_isomeric").source_row_id.transform("size")
    rows["records_per_canonical"] = counts.astype("Int64")
    groups = rows.loc[exact].groupby("canonical_isomeric").pIC50.agg(["size", "min", "max"])
    groups["span"] = groups["max"] - groups["min"]
    high = groups.loc[
        groups["size"].ge(2)
        & (groups.span.ge(span) | np.isclose(groups.span, span, rtol=0, atol=1e-12))
    ]
    discordant = exact & rows.canonical_isomeric.isin(high.index)
    rows["exact_group_span"] = rows.canonical_isomeric.map(groups.span)
    for state in rows.activity_state.unique():
        if state != "exact_positive_nM":
            flag(rows.activity_state.eq(state), state)
    flag(rows.canonical_isomeric.isna(), "missing_or_invalid_smiles")
    flag(rows.fragment_count.gt(1), "multiple_fragments")
    flag(rows.identical_raw_row, "identical_raw_row")
    flag(raw["Potential Duplicate"].eq("1"), "potential_duplicate")
    flag(~raw["Data Validity Comment"].isin(MISSING), "validity_comment")
    flag(exact & delta.isna(), "exact_without_comparable_pchembl")
    flag(mismatch, "pchembl_mismatch")
    flag(discordant, "discordant_exact_group")
    rows["review_reasons"] = ["|".join(labels) for labels in reasons]
    diagnostic = [
        "source_row_id",
        *CONTEXT,
        "canonical_isomeric",
        "fragment_count",
        "relation",
        "activity_state",
        "pIC50",
        "pchembl_minus_pIC50",
        "exact_group_span",
        "records_per_canonical",
        "review_reasons",
    ]
    review = rows.loc[rows.review_reasons.ne(""), diagnostic]
    discord = rows.loc[discordant, diagnostic].sort_values(["canonical_isomeric", "pIC50"])
    assay_keys = [ASSAY, DOC, "Document Year", "Assay Type", "BAO Label", "Assay Description"]
    assays = rows.groupby(assay_keys, as_index=False).agg(
        rows=("source_row_id", "size"),
        exact=("pIC50", "count"),
        structures=("canonical_isomeric", "nunique"),
        censored=("activity_state", lambda s: int(s.eq("censored").sum())),
    )
    stats = rows.pIC50.describe()
    years = number(rows["Document Year"]).dropna()
    summary = {
        "rows": len(raw),
        "columns": len(raw.columns),
        "distinct_text_smiles": distinct(raw[SMILES]),
        "distinct_molecule_ids": distinct(raw[MOL]),
        "distinct_canonical": rows.canonical_isomeric.nunique(),
        "valid_structure_rows": int(rows.canonical_isomeric.notna().sum()),
        "missing_smiles_rows": int(raw[SMILES].isin(MISSING).sum()),
        "invalid_nonmissing_smiles_rows": int(
            (~raw[SMILES].isin(MISSING) & rows.canonical_isomeric.isna()).sum()
        ),
        "multifragment_rows": int(rows.fragment_count.gt(1).sum()),
        "multifragment_structures": rows.loc[
            rows.fragment_count.gt(1), "canonical_isomeric"
        ].nunique(),
        "assays": distinct(raw[ASSAY]),
        "documents": distinct(raw[DOC]),
        "year_range": [int(years.min()), int(years.max())] if not years.empty else [],
        "frequencies": {
            k: frequencies(rows[k])
            for k in [
                "Standard Type",
                "Standard Relation",
                "relation",
                "Standard Units",
                "Target ChEMBL ID",
                "Target Name",
                "Target Organism",
                "Assay Type",
                "BAO Label",
                "Potential Duplicate",
                "Data Validity Comment",
                "activity_state",
            ]
        },
        "positive_standard_values": int(rows.value_numeric.gt(0).sum()),
        "exact_text_smiles": distinct(raw.loc[exact, SMILES]),
        "exact_canonical": len(groups),
        "exact_repeated_canonical": int(groups["size"].gt(1).sum()),
        "pIC50_stats": {k: None if pd.isna(v) else float(v) for k, v in stats.items()},
        "comparable_pchembl_rows": int(delta.notna().sum()),
        "pchembl_mismatch_rows": int(mismatch.sum()),
        "identical_raw_rows_all_members": int(rows.identical_raw_row.sum()),
        "identical_raw_rows_beyond_first": int(raw.duplicated().sum()),
        "repeated_canonical_groups": rows.loc[counts.gt(1), "canonical_isomeric"].nunique(),
        "discordant_exact_groups": len(high),
        "discordant_exact_rows": len(discord),
        "review_rows": len(review),
        "review_reason_counts": dict(Counter(reason for rr in reasons for reason in rr)),
    }
    tables = {
        "audited_records": rows,
        "data_quality": pd.DataFrame(quality),
        "review_cases": review,
        "discordant_measurements": discord,
        "assays": assays,
    }
    return summary, tables


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--span", type=float, default=1.0)
    parser.add_argument(
        "--data-only",
        action="store_true",
        help="Auditar o CSV sem os materiais acadêmicos distribuídos separadamente.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    files = (SOURCE,) if args.data_only else (SOURCE, WORKFLOW, REQUIREMENTS)
    digests = {str(path): sha256(path) for path in files}
    expected = {}
    for line in Path("references.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        expected[name] = digest
    if args.data_only:
        expected = {str(SOURCE): expected[str(SOURCE)]}
    if digests != expected:
        raise ValueError("As fontes divergem do manifesto SHA-256.")
    summary, tables = audit(read_raw(SOURCE), args.tolerance, args.span)
    summary["source_sha256"] = digests
    summary["parameters"] = {
        "pchembl_abs_tolerance": args.tolerance,
        "exact_group_min_span": args.span,
        "source_row_id_base": 1,
        "activity_units": "nM",
    }
    summary["versions"] = {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        **{k: version(k) for k in ("rdkit", "numpy", "pandas")},
    }
    metrics, output = Path("results/metrics"), Path("results/tables")
    for path in (metrics, output):
        path.mkdir(exist_ok=True, parents=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    summary["audited_records_sha256"] = sha256(output / "audited_records.csv")
    (metrics / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    if not args.data_only:
        (metrics / "workflow_inventory.json").write_text(
            json.dumps(workflow_inventory(WORKFLOW), indent=2, ensure_ascii=False, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
    logging.getLogger(__name__).info(
        "Auditados %s registros. %s registros com motivos de revisão.",
        summary["rows"],
        summary["review_rows"],
    )


if __name__ == "__main__":
    main()
