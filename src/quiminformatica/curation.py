"""Curadoria da Etapa 2 a partir da saída auditada da Etapa 1."""

"construcao das duas bases"

import json
import logging
import platform
from functools import lru_cache
from hashlib import sha256 as digest
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from quiminformatica.audit import ASSAY, DOC, MOL, SCHEMA, SMILES, SOURCE, number, read_raw, sha256

AUDITED = Path("results/tables/audited_records.csv")
AUDIT_SUMMARY = Path("results/metrics/audit_summary.json")
SPAN = 1.0
TOLERANCE = 0.05
CONTEXT = [
    ASSAY,
    DOC,
    "Assay Description",
    "Assay Type",
    "BAO Label",
    "Assay Organism",
    "Assay Parameters",
    "Assay Variant Accession",
    "Assay Variant Mutation",
    "Properties",
]
MISSING = {"", "None"}


def stereo_signature(mol: Chem.Mol) -> list:
    return sorted(
        (str(info.type), str(info.specified), str(info.descriptor))
        for info in Chem.FindPotentialStereo(mol)
    )


@lru_cache(maxsize=8192)
def standardize(smiles: str) -> dict:
    if smiles.strip() in MISSING:
        return {"transformation": "missing_smiles"}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        return {"transformation": "invalid_smiles"}
    before = Chem.MolToSmiles(mol, isomericSmiles=True)
    normalized = rdMolStandardize.Normalize(mol)
    Chem.SanitizeMol(normalized)
    before_fragments = len(Chem.GetMolFrags(mol))
    after_fragments = Chem.GetMolFrags(normalized, asMols=True)
    before_charge = Chem.GetFormalCharge(mol)
    after_charge = Chem.GetFormalCharge(normalized)
    candidate = Chem.MolToSmiles(normalized, isomericSmiles=True)
    result = {
        "canonical_before": before,
        "normalized_candidate": candidate,
        "charge_before": before_charge,
        "charge_candidate": after_charge,
        "fragments_before": before_fragments,
        "fragments_candidate": len(after_fragments),
    }
    # Em estruturas com estereoquímica potencial, retenha a representação auditável
    # se a normalização gerar uma chave diferente que exija validação individual.
    if (
        before_charge != after_charge
        or before_fragments != len(after_fragments)
        or (candidate != before and (stereo_signature(mol) or stereo_signature(normalized)))
    ):
        normalized = mol
        result["transformation"] = "normalization_held_for_review"
    else:
        result["transformation"] = "normalized" if candidate != before else "unchanged"
    canonical = Chem.MolToSmiles(normalized, isomericSmiles=True)
    result.update(
        structure_id="S-" + digest(canonical.encode()).hexdigest(),
        curated_smiles=canonical,
        formal_charge=Chem.GetFormalCharge(normalized),
        fragments=len(Chem.GetMolFrags(normalized)),
        fragment_smiles=json.dumps(
            sorted(Chem.MolToSmiles(f) for f in Chem.GetMolFrags(normalized, asMols=True)),
            ensure_ascii=False,
        ),
        raw_to_canonical_changed=smiles != before,
    )
    return result


def summarize_activity(values: pd.Series) -> dict:
    return {
        "n_exact": len(values),
        "pIC50_median": float(values.median()),
        "pIC50_min": float(values.min()),
        "pIC50_max": float(values.max()),
        "pIC50_span": float(values.max() - values.min()),
        "pIC50_sd": float(values.std()) if len(values) > 1 else None,
    }


def joined(series: pd.Series) -> str:
    return "|".join(dict.fromkeys(series.astype(str)))


# Pares ensaio/molécula verificados na revisão bibliográfica de docs/decisions.md.
REVIEW_HOLDS = {
    ("CHEMBL5326511", "CHEMBL5437573"): "possible_scale_reexpression",
    ("CHEMBL5326511", "CHEMBL5394366"): "possible_scale_reexpression",
    ("CHEMBL5326511", "CHEMBL5403163"): "possible_scale_reexpression",
    ("CHEMBL5147056", "CHEMBL1269725"): "possible_scale_reexpression",
    ("CHEMBL5147056", "CHEMBL5169822"): "possible_scale_reexpression",
    ("CHEMBL5147056", "CHEMBL92579"): "possible_scale_reexpression",
    ("CHEMBL5246295", "CHEMBL5270249"): "unverified_dose_response",
}


def conflicts_with_bound(group):
    censored = group.loc[group.activity_state.eq("censored") & group["Standard Units"].eq("nM")]
    for _, row in censored.iterrows():
        bound = number(pd.Series([row["Standard Value"]])).iloc[0]
        if pd.isna(bound) or bound <= 0:
            continue
        same = group[CONTEXT].eq(row[CONTEXT]).all(axis=1)
        values = number(group.loc[same & group.qsar_status.eq("pending"), "Standard Value"])
        relation = str(row["Standard Relation"]).strip().rstrip("'")
        if relation in {">", ">>"} and values.le(bound).any():
            return True
        if relation in {"<", "<<"} and values.ge(bound).any():
            return True
        if relation == ">=" and values.lt(bound).any():
            return True
        if relation == "<=" and values.gt(bound).any():
            return True
    return False


def curate(audited: pd.DataFrame) -> tuple[dict, dict]:
    records = audited.join(
        pd.DataFrame(audited[SMILES].map(standardize).tolist(), index=audited.index)
    )
    if "structure_id" not in records:
        records["structure_id"] = None
    valid = records.structure_id.notna()
    if (
        valid.any()
        and not records.loc[valid, "canonical_before"]
        .eq(records.loc[valid, "canonical_isomeric"])
        .all()
    ):
        raise ValueError("A representação anterior diverge da auditoria.")
    records["exact_pIC50"] = number(records.pIC50)
    exact = records.activity_state.eq("exact_positive_nM")
    expected = 9 - np.log10(number(records["Standard Value"]).where(exact))
    if not exact.equals(records.exact_pIC50.notna()) or not np.allclose(
        records.exact_pIC50, expected, equal_nan=True, atol=1e-10, rtol=0
    ):
        raise ValueError("O estado de atividade diverge do pIC50 auditado.")
    delta = (number(records["pChEMBL Value"]) - records.exact_pIC50).abs()
    records["scale_conflict"] = delta.gt(TOLERANCE) & ~np.isclose(
        delta, TOLERANCE, rtol=0, atol=1e-12
    )
    records["identical_copy"] = records.duplicated(subset=SCHEMA, keep="first")
    records["structure_status"] = np.where(valid, "included", records.transformation)
    records["qsar_status"] = records.activity_state
    records.loc[exact, "qsar_status"] = "pending"
    records.loc[exact & ~valid, "qsar_status"] = "invalid_structure"
    records.loc[exact & records.identical_copy & valid, "qsar_status"] = "identical_record_copy"
    records.loc[exact & records.scale_conflict & valid, "qsar_status"] = "scale_conflict"
    records["structure_qsar_decision"] = "no_eligible_exact"

    structural, supervised, decisions, strata = [], [], [], []
    for structure_id, group in records.loc[valid].groupby("structure_id", sort=True):
        first = group.iloc[0]
        identity = {"structure_id": structure_id, "curated_smiles": first.curated_smiles}
        structural.append(
            {
                **identity,
                "molecule_ids": joined(group[MOL]),
                "n_records": len(group),
                "source_row_ids": joined(group.source_row_id),
                "n_canonical_before": group.canonical_before.nunique(),
                "fragments": first.fragments,
                "formal_charge": first.formal_charge,
            }
        )
        pending = group.loc[group.qsar_status.eq("pending")]
        contexts = pending.groupby(CONTEXT, sort=False, dropna=False)
        pvalues = pending.exact_pIC50
        span = pvalues.max() - pvalues.min()
        discordant = bool(span >= SPAN or np.isclose(span, SPAN, rtol=0, atol=1e-12))
        missing_context = (
            len(pending) > 1
            and pending[[ASSAY, DOC, "Assay Description"]].isin(MISSING).any().any()
        )
        status = "included"
        if pending.empty:
            status = "no_eligible_exact"
        elif conflicts_with_bound(group):
            status = "conflicting_censored_bound"
        elif holds := {
            REVIEW_HOLDS[key] for key in zip(pending[ASSAY], pending[MOL]) if key in REVIEW_HOLDS
        }:
            status = "|".join(sorted(holds))
        elif discordant:
            status = "unresolved_discordance"
        elif missing_context:
            status = "incomplete_context"
        elif contexts.ngroups > 1:
            status = "multiple_unverified_contexts"
        records.loc[group.index, "structure_qsar_decision"] = status
        records.loc[pending.index, "qsar_status"] = status
        decisions.append(
            {
                **identity,
                "decision": status,
                "n_source_exact": int(exact.loc[group.index].sum()),
                "n_candidate_exact": len(pending),
                "n_contexts": contexts.ngroups,
                "candidate_span": None if pending.empty else float(span),
                "candidate_row_ids": joined(pending.source_row_id),
            }
        )
        if status == "included":
            supervised.append(
                {
                    **identity,
                    **summarize_activity(pvalues),
                    "source_row_ids": joined(pending.source_row_id),
                    ASSAY: pending.iloc[0][ASSAY],
                    DOC: pending.iloc[0][DOC],
                }
            )
        elif not pending.empty:
            for key, subset in contexts:
                levels = subset.exact_pIC50
                stats = summarize_activity(levels)
                # Exportar evidência para revisão sem gerar alvos para grupos retidos.
                del stats["pIC50_median"]
                strata.append(
                    {
                        **identity,
                        **dict(zip(CONTEXT, key, strict=True)),
                        **stats,
                        "source_row_ids": joined(subset.source_row_id),
                        "decision": status,
                    }
                )

    tables = {
        "structural": pd.DataFrame(structural),
        "supervised": pd.DataFrame(supervised),
        "curation_trace": records,
        "curation_decisions": pd.DataFrame(decisions),
        "held_assay_contexts": pd.DataFrame(strata),
        "censored_records": records.loc[
            records.activity_state.isin(["censored", "reported_interval"])
        ],
    }
    summary = {
        "source_records": len(records),
        "source_exact_records": int(exact.sum()),
        "source_canonical_structures": records.canonical_isomeric.replace("", None).nunique(),
        "source_exact_canonical_structures": records.loc[exact, "canonical_isomeric"]
        .replace("", None)
        .nunique(),
        "structural_structures": len(structural),
        "supervised_structures": len(supervised),
        "supervised_input_records": int(records.qsar_status.eq("included").sum()),
        "censored_records": len(tables["censored_records"]),
        "retained_flags_in_supervised_inputs": {
            "potential_duplicate": int(
                (records.qsar_status.eq("included") & records["Potential Duplicate"].eq("1")).sum()
            ),
            "validity_comment": int(
                (
                    records.qsar_status.eq("included")
                    & ~records["Data Validity Comment"].isin(MISSING)
                ).sum()
            ),
        },
        "identical_copies_beyond_first": int(records.identical_copy.sum()),
        "row_qsar_status": records.qsar_status.value_counts().to_dict(),
        "structural_decisions": pd.Series([row["decision"] for row in decisions], dtype=str)
        .value_counts()
        .to_dict(),
        "row_transformations": records.transformation.value_counts().to_dict(),
        "parameters": {
            "discordance_min_span": SPAN,
            "pchembl_abs_tolerance": TOLERANCE,
            "comparability_fields": CONTEXT,
        },
    }
    return summary, tables


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    provenance = json.loads(AUDIT_SUMMARY.read_text())
    source_hash = sha256(SOURCE)
    if source_hash != provenance["source_sha256"][str(SOURCE)]:
        raise ValueError("O CSV de origem diverge do manifesto da Etapa 1.")
    if sha256(AUDITED) != provenance.get("audited_records_sha256"):
        raise ValueError("Registros auditados inconsistentes. Execute a auditoria novamente.")
    audited = pd.read_csv(AUDITED, dtype=str, keep_default_na=False)
    raw = read_raw(SOURCE)
    if (
        audited.source_row_id.tolist() != [str(i) for i in range(1, len(raw) + 1)]
        or not audited[SCHEMA].eq(raw[SCHEMA]).all().all()
    ):
        raise ValueError("A tabela auditada diverge dos registros originais.")
    summary, tables = curate(audited)
    summary["source_sha256"] = {str(p): sha256(p) for p in (SOURCE, AUDITED, AUDIT_SUMMARY)}
    summary["versions"] = {
        "python": platform.python_version(),
        **{k: version(k) for k in ("rdkit", "numpy", "pandas")},
    }
    for name, frame in tables.items():
        directory = Path(
            "data/processed" if name in ("structural", "supervised") else "results/tables"
        )
        directory.mkdir(parents=True, exist_ok=True)
        frame.to_csv(directory / f"{name}.csv", index=False)
    path = Path("results/metrics/curation_summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    logging.getLogger(__name__).info(
        "Curadas %s estruturas. %s no conjunto supervisionado.",
        summary["structural_structures"],
        summary["supervised_structures"],
    )


if __name__ == "__main__":
    main()
