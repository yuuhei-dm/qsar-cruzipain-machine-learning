import pandas as pd
import pytest

from quiminformatica.audit import ASSAY, DOC, MOL, SCHEMA, SMILES
from quiminformatica.curation import AUDITED, curate, standardize


def observation(row_id, smiles, pic50="7.0", **fields):
    row = dict.fromkeys(SCHEMA, "")
    row.update(
        {
            MOL: "CHEMBL1",
            ASSAY: "A",
            DOC: "D",
            "Assay Description": "described assay",
            SMILES: smiles,
            "Standard Type": "IC50",
            "Standard Relation": "='",
            "Standard Value": str(10 ** (9 - float(pic50))) if pic50 else "",
            "Standard Units": "nM",
            "Potential Duplicate": "0",
            "Compound Key": str(row_id),
            "source_row_id": str(row_id),
            "canonical_isomeric": standardize(smiles).get("canonical_before", ""),
            "activity_state": "exact_positive_nM" if pic50 else "missing_relation",
            "pIC50": pic50,
        }
    )
    row.update(fields)
    return row


def test_structural_standardization():
    assert standardize("OCC")["structure_id"] == standardize("CCO")["structure_id"]
    for left, right in [("C/C=C/C", "C/C=C\\C"), ("N[C@H](F)C", "N[C@@H](F)C")]:
        assert standardize(left)["structure_id"] != standardize(right)["structure_id"]
    salt = standardize("[Na+].CC(=O)[O-]")
    assert salt["fragments"] == 2
    assert "[Na+]" in salt["curated_smiles"] and "[O-]" in salt["curated_smiles"]
    assert "structure_id" not in standardize("C(C)(C)(C)(C)C")


def test_aggregation_copies_flags_and_censoring():
    first = observation(1, "CCO", **{"Potential Duplicate": "1"})
    duplicate = {**first, "source_row_id": "2"}
    repeat = observation(3, "OCC", "7.5", **{"Data Validity Comment": "Outside typical range"})
    censored = observation(
        4, "CCO", "", **{"activity_state": "censored", "Standard Relation": ">'"}
    )
    summary, tables = curate(pd.DataFrame([first, duplicate, repeat, censored]))
    row = tables["supervised"].iloc[0]
    assert row.n_exact == 2
    assert row.pIC50_median == 7.25
    assert row.pIC50_span == 0.5
    assert row.pIC50_sd == pytest.approx(0.35355339)
    assert tables["curation_trace"].qsar_status.tolist() == [
        "included",
        "identical_record_copy",
        "included",
        "censored",
    ]
    assert len(tables["structural"]) == len(tables["censored_records"]) == 1
    assert tables["censored_records"].iloc[0]["Standard Relation"] == ">'"
    assert summary["retained_flags_in_supervised_inputs"] == {
        "potential_duplicate": 1,
        "validity_comment": 1,
    }


@pytest.mark.parametrize("field", [ASSAY, DOC, "Assay Description", "Properties"])
def test_contexts_held_even_for_small_differences(field):
    raw = pd.DataFrame([observation(1, "CCO"), observation(2, "CCO", "7.2", **{field: "other"})])
    _, tables = curate(raw)
    assert tables["supervised"].empty
    assert list(tables["curation_trace"].qsar_status.unique()) == ["multiple_unverified_contexts"]
    assert len(tables["held_assay_contexts"]) == 2


def test_discordance_at_boundary_and_scale_conflict():
    raw = pd.DataFrame(
        [
            observation(1, "CCO"),
            observation(2, "CCO", "8.0"),
            observation(3, "CCC", **{"pChEMBL Value": "10.0"}),
            observation(4, "CCN", ""),
            observation(5, "invalid"),
        ]
    )
    _, tables = curate(raw)
    assert tables["supervised"].empty
    assert len(tables["structural"]) == 3
    assert tables["curation_trace"].qsar_status.tolist() == [
        "unresolved_discordance",
        "unresolved_discordance",
        "scale_conflict",
        "missing_relation",
        "invalid_structure",
    ]


def test_real_counts_reconcile_and_raw_fields_survive():
    audited = pd.read_csv(AUDITED, dtype=str, keep_default_na=False)
    summary, tables = curate(audited)
    trace = tables["curation_trace"]
    pd.testing.assert_frame_equal(trace[audited.columns], audited)
    assert sum(summary["row_qsar_status"].values()) == len(audited)
    assert tables["structural"].n_records.sum() == len(audited)
    main = tables["supervised"]
    assert main.structure_id.is_unique
    assert set(main.structure_id) <= set(tables["structural"].structure_id)
    assert main.n_exact.sum() == trace.qsar_status.eq("included").sum()
    assert set("|".join(main.source_row_ids).split("|")) == set(
        trace.loc[trace.qsar_status.eq("included"), "source_row_id"]
    )
    assert set(trace.loc[trace.scale_conflict, MOL]) == {"CHEMBL4594870", "CHEMBL4596414"}


def test_activity_must_match_concentration():
    with pytest.raises(ValueError, match="pIC50"):
        curate(pd.DataFrame([observation(1, "CCO", **{"Standard Value": "124000", "pIC50": "99"})]))


def test_reviewed_records_and_documented_interval():
    audited = pd.read_csv(AUDITED, dtype=str, keep_default_na=False)
    _, tables = curate(audited)
    trace = tables["curation_trace"].set_index("source_row_id")
    assert trace.at["709", "qsar_status"] == "reported_interval"
    assert float(trace.at["709", "interval_lower_nM"]) == 20000
    assert float(trace.at["709", "interval_upper_nM"]) == 50000
    assert pd.isna(trace.at["709", "exact_pIC50"])
    assert trace.at["240", "qsar_status"] == "conflicting_censored_bound"
    assert trace.at["1048", "qsar_status"] == "censored"
    assert trace.at["771", "qsar_status"] == "unverified_dose_response"
    assert (
        trace.loc[["747", "1046", "978", "199", "552", "692"], "qsar_status"]
        .eq("possible_scale_reexpression")
        .all()
    )


def test_bound_checked_only_within_same_assay_context():
    exact = observation(1, "CCO")
    bound = observation(
        2,
        "CCO",
        "",
        **{
            "activity_state": "censored",
            "Standard Relation": ">'",
            "Standard Value": "1000",
            ASSAY: "different",
        },
    )
    _, separate = curate(pd.DataFrame([exact, bound]))
    assert separate["supervised"].iloc[0].n_exact == 1
    _, same = curate(pd.DataFrame([exact, {**bound, ASSAY: exact[ASSAY]}]))
    assert same["supervised"].empty
    assert same["curation_trace"].qsar_status.tolist() == ["conflicting_censored_bound", "censored"]
