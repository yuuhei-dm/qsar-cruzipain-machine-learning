import json
from pathlib import Path

import pandas as pd
import pytest

from quiminformatica.audit import (
    ASSAY,
    DOC,
    MOL,
    REQUIREMENTS,
    SCHEMA,
    SMILES,
    SOURCE,
    WORKFLOW,
    audit,
    inspect_smiles,
    normalize_relation,
    read_raw,
    sha256,
)
from quiminformatica.workflow import workflow_inventory

WORKFLOW_SNAPSHOT = Path("results/metrics/workflow_inventory.json")


def record(value="10", relation="='", unit="nM", **changes):
    row = dict.fromkeys(SCHEMA, "")
    row.update(
        {
            MOL: "M",
            ASSAY: "A",
            DOC: "D",
            SMILES: "CCO",
            "Standard Type": "IC50",
            "Standard Relation": relation,
            "Standard Value": value,
            "Standard Units": unit,
            "Potential Duplicate": "0",
            "Document Year": "2020",
            "pChEMBL Value": "8.00",
        }
    )
    row.update(changes)
    return row


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("='", "="),
        (">'", ">"),
        (">>'", ">>"),
        ("<'", "<"),
        ("", ""),
        ("?", "?"),
        ("=", "="),
    ],
)
def test_relation(raw, expected):
    assert normalize_relation(raw) == expected


def test_censoring_conversion_and_missing():
    examples = [
        record(),
        record("1000"),
        record("100", ">'"),
        record("10", ">>'"),
        record("2", "<'"),
        record("", ""),
        record("0"),
        record("-1"),
        record("NaN"),
        record("inf"),
        record("text"),
        record(unit="uM"),
        record(**{"Standard Type": "Ki"}),
    ]
    raw = pd.DataFrame(examples)
    summary, tables = audit(raw)
    rows = tables["audited_records"]
    pd.testing.assert_frame_equal(rows[raw.columns], raw)
    assert rows.source_row_id.tolist() == list(range(1, len(raw) + 1))
    assert rows.pIC50.iloc[:2].tolist() == [8, 6]
    assert rows.pIC50.iloc[2:].isna().all()
    assert sum(summary["frequencies"]["activity_state"].values()) == len(raw)
    assert summary["frequencies"]["activity_state"]["censored"] == 3
    assert sum(tables["assays"].rows) == len(rows)
    assert (
        tables["data_quality"].present
        + tables["data_quality"]["empty"]
        + tables["data_quality"].literal_None
        == len(raw)
    ).all()


def test_stereo_salts_and_invalid():
    assert inspect_smiles("C/C=C/C")[0] != inspect_smiles("C/C=C\\C")[0]
    assert inspect_smiles("N[C@H](F)C")[0] != inspect_smiles("N[C@@H](F)C")[0]
    assert inspect_smiles("CCO") == inspect_smiles("OCC")
    assert inspect_smiles("[Na+].CC(=O)[O-]")[1] == 2
    for value in ("", "invalid", "None", "C(C)(C)(C)(C)C"):
        assert inspect_smiles(value) == (None, None)


def test_repeats_discordance_and_tolerance():
    original = record(**{"pChEMBL Value": "8.05"})
    raw = pd.DataFrame(
        [
            original,
            original.copy(),
            record("100", **{SMILES: "OCC", ASSAY: "B", DOC: "other", "pChEMBL Value": "7.051"}),
            record("10000", ">'"),
            record(**{SMILES: "C", "pChEMBL Value": ""}),
        ]
    )
    summary, tables = audit(raw)
    assert summary["distinct_text_smiles"] == 3
    assert summary["distinct_canonical"] == 2
    assert summary["identical_raw_rows_all_members"] == 2
    assert summary["identical_raw_rows_beyond_first"] == 1
    assert summary["discordant_exact_groups"] == 1
    assert set(tables["discordant_measurements"].source_row_id) == {1, 2, 3}
    assert summary["pchembl_mismatch_rows"] == 1
    assert summary["comparable_pchembl_rows"] == 3
    assert audit(raw, span=1.1)[0]["discordant_exact_groups"] == 0


def test_no_exact_or_valid_structure():
    summary, _ = audit(pd.DataFrame([record("", "", **{SMILES: "", "Document Year": "None"})]))
    assert summary["pIC50_stats"]["mean"] is None
    assert not summary["exact_canonical"]
    json.dumps(summary, allow_nan=False)


def test_schema(tmp_path):
    path = tmp_path / "example.csv"
    path.write_text("SMILES,Value\nCC,1\n")
    with pytest.raises(ValueError, match="Cabeçalho"):
        read_raw(path)
    path.write_text(",".join(SCHEMA) + "\nCC,1\n")
    with pytest.raises(ValueError, match="Registro 1"):
        read_raw(path)


def manifest_digest(path):
    expected = {
        name: digest
        for digest, name in (
            line.split(maxsplit=1) for line in Path("references.sha256").read_text().splitlines()
        )
    }
    return expected[str(path)]


def test_source_matches_manifest():
    assert sha256(SOURCE) == manifest_digest(SOURCE)


def test_workflow_inventory():
    if not WORKFLOW_SNAPSHOT.is_file():
        pytest.skip("Inventário do workflow disponível com os materiais acadêmicos.")
    graphs = json.loads(WORKFLOW_SNAPSHOT.read_text())
    root = graphs["CheminfoGRAD/workflow.knime"]
    assert {(e["sourceID"], e["destID"]) for e in root["edges"]} == {(445, 28), (28, 443)}
    desc = graphs["CheminfoGRAD/DESC8 (#443)/workflow.knime"]["nodes"]
    calcs = graphs["CheminfoGRAD/Calculo Prop (#28)/workflow.knime"]["nodes"]
    assert calcs["18"]["columnName"] == "SMILES"
    selected = set(calcs["24"]["selectedDescriptors"][0])
    for node in ("93", "94"):
        columns = {v.lower() for v in desc[node]["included_names"][0]}
        assert {s for s in selected if s.lower() not in columns} == {"smr"}
        assert len(selected) == 9


def test_original_workflow_matches_inventory():
    if not (WORKFLOW.is_file() and REQUIREMENTS.is_file() and WORKFLOW_SNAPSHOT.is_file()):
        pytest.skip("Materiais acadêmicos disponíveis separadamente.")
    for name in (WORKFLOW, REQUIREMENTS):
        assert sha256(name) == manifest_digest(name)
    graphs = json.loads(WORKFLOW_SNAPSHOT.read_text())
    assert workflow_inventory(WORKFLOW) == graphs
