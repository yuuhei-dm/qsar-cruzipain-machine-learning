import pandas as pd
import pytest
from rdkit import Chem

from quiminformatica.descriptors import (
    DESCRIPTORS,
    LIMITS,
    calculate,
    characterize,
    lipinski,
    selection_profile,
)


def test_lipinski_boundaries():
    assert lipinski(LIMITS)["strict_pass"]
    for key in LIMITS:
        flags = lipinski({**LIMITS, key: LIMITS[key] + 0.001})
        assert flags[f"violation_{key}"]
        assert flags["violations"] == 1
        assert flags["up_to_one_pass"]
    assert lipinski({key: limit + 1 for key, limit in LIMITS.items()})["violations"] == 4


def test_simple_molecules():
    ethanol = calculate(Chem.MolFromSmiles("CCO"))
    benzene = calculate(Chem.MolFromSmiles("c1ccccc1"))
    assert set(ethanol) == set(DESCRIPTORS)
    assert ethanol["MolWt"] == pytest.approx(46.069, abs=0.001)
    assert ethanol["ExactMW"] == pytest.approx(46.041865, abs=0.000001)
    assert ethanol["TPSA"] == pytest.approx(20.23)
    assert ethanol["NumHBD"] == ethanol["NumHBA"] == 1
    assert ethanol["FractionCSP3"] == 1
    assert benzene["NumAromaticRings"] == 1
    assert benzene["FractionCSP3"] == 0
    assert calculate(Chem.MolFromSmiles("CCCC"))["NumRotatableBonds"] == 1


def test_fragments_stay_in_primary_structure():
    original = pd.DataFrame({"structure_id": ["salt"], "curated_smiles": ["CC(=O)[O-].[Na+]"]})
    properties, sensitivity = characterize(original)
    assert properties.iloc[0].curated_smiles == original.iloc[0].curated_smiles
    assert sensitivity.iloc[0].scenario_smiles == "CC(=O)[O-]"
    assert sensitivity.iloc[0].delta_MolWt == pytest.approx(-22.99, abs=0.001)


def test_selection_keeps_missing_activity_separate():
    structures = pd.DataFrame(
        {"structure_id": list("abcd"), "scaffold": ["c1ccccc1", "C1CC1", "", ""]}
    )
    supervised = pd.DataFrame({"structure_id": ["a"]})
    trace = pd.DataFrame(
        {
            "structure_id": list("abcd"),
            "exact_pIC50": [6.0, 7.0, 8.0, None],
            "scale_conflict": [False, False, True, False],
            "identical_copy": False,
            "structure_qsar_decision": [
                "included",
                "unresolved_discordance",
                "no_eligible_exact",
                "no_eligible_exact",
            ],
        }
    )
    selected, profile = selection_profile(structures, supervised, trace)
    assert selected.has_exact.sum() == 3
    assert selected.screening_median.notna().sum() == 2
    cyclic = profile.loc[profile.population.eq("with_exact")]
    assert cyclic.expected_scaffold_richness.tolist() == [1, 1]
    assert cyclic.n_shared_scaffolds.sum() == 0


def test_incomplete_lipinski_and_empty_fragment_report():
    with pytest.raises(ValueError, match="finitos"):
        lipinski({**LIMITS, "MolWt": float("nan")})
    _, sensitivity = characterize(pd.DataFrame({"structure_id": ["a"], "curated_smiles": ["CC"]}))
    assert sensitivity.empty and {"whole_violations", "scenario_violations"} <= set(sensitivity)
