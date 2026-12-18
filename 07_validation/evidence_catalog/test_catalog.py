import pytest

from scripts.evidence_catalog import catalog as c


def test_chemistry_is_not_identity():
    assert c.chemistry("ssRNA") == ("RNA", "as_labelled")
    assert c.chemistry("modified-RNA") == ("RNA", "modified")
    assert c.chemistry("unknown") == ("unresolved", "unresolved")


def test_interaction_count_is_not_molecule_count():
    index = c.index_materials([("x", "RNA"), ("y", "DNA")])
    counts, linked = c.interaction_totals(index, [("x", "Protein"), ("x", "Cell")])
    assert linked == 1 and sum(counts.values()) == 2
    with pytest.raises(ValueError):
        c.index_materials([("x", "RNA"), ("x", "DNA")])
    with pytest.raises(ValueError):
        c.interaction_totals(index, [("unlinked", "Protein")])


def test_multiple_proteins_and_keywords_are_only_composition_evidence():
    totals, keys, mentions = c.composition_counts([("X", "nanobody", "3", "1", "0")])
    assert totals[(2, 1, 0)] == 1 and keys == {"X"} and mentions == 1
    with pytest.raises(ValueError):
        c.composition_counts([("y", "", "-1", "0", "0")])
    with pytest.raises(ValueError):
        c.composition_counts([("y", "", "1", "0", "0"), ("Y", "", "1", "0", "0")])


@pytest.mark.parametrize("change", [
    {"material": "RNA", "role": "nanobody"},
    {"role": "nucleotide_aptamer", "material": "protein"},
    {"material": "protein", "role": "nanobody", "evidence": "composition"},
    {"unit": "index_row", "evidence": "reported_interaction"},
    {"location": "publication_only"},
    {"count": -1},
])
def test_unsupported_assertions_are_rejected(change):
    row = dict(material="DNA", role="nucleotide_aptamer", evidence="material_annotation",
               location="local", count=1, unit="database_row")
    with pytest.raises(ValueError):
        c.validate_group({**row, **change})


@pytest.mark.skipif(not all((c.ROOT / name).exists() for name in
                            [c.TEXAS, c.APTAMERS, c.INTERACTIONS, c.STRUCTURES]),
                    reason="Local metadata unavailable")
def test_real_catalog_keeps_local_and_public_counts_distinct():
    data = c.catalog()
    external = [g for g in data["groups"] if g["location"] == "publication_only"]
    assert external and all(g["citation"].startswith("https://") for g in external)
    assert all(g["role"] == "unassigned" for g in data["groups"] if g["evidence"] == "composition")
