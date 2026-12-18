import gzip

import numpy as np
import pytest
from Bio.PDB.PDBExceptions import PDBConstructionException

from conftest import mmcif
from scripts.archive import reader
from scripts.archive.config import load_config
from scripts.core.structure_loading import load_structure

PDB = b"ATOM      1  CA  ALA A   1      12.560  13.207  12.011  1.00 20.00           C  \nEND\n"


@pytest.mark.parametrize("name,entry,fmt", [
    ("1abc.cif", "1abc", "mmcif"), ("1ABC.cif.gz", "1ABC", "mmcif"), ("1ABC.CIF.GZ", "1ABC", "mmcif"),
    ("x/1ABC.pdb", "1ABC", "pdb"), ("1ABC.pdb.gz", "1ABC", "pdb"), ("a.b.cif.gz", "a.b", "mmcif")])
def test_names(name, entry, fmt):
    assert (reader.structure_id(name), reader.structure_format(name)) == (entry, fmt)


def test_unsupported_names_are_rejected():
    for name in ("ids.txt", "1ABC.gz", "1ABC.cif.gz.part"):
        assert not reader.is_structure_file(name)
        with pytest.raises(ValueError):
            reader.structure_format(name)


def test_listing_keeps_one_file_per_entry(tmp_path):
    for name in ("2ABC.cif.gz", "1ABC.cif.gz", "1ABC.cif", "3ABC.pdb", "manifest.csv", "4ABC.cif.gz.part"):
        (tmp_path / name).touch()
    assert [p.name for p in reader.iter_structure_files(tmp_path)] == ["1ABC.cif", "2ABC.cif.gz", "3ABC.pdb"]
    assert [p.name for p in reader.iter_structure_files(tmp_path, ("mmcif",))] == ["1ABC.cif", "2ABC.cif.gz"]
    assert reader.find_structure(tmp_path, "2ABC").name == "2ABC.cif.gz"
    assert reader.find_structure(tmp_path, "9ABC") is None


def test_plain_and_compressed_files_give_the_same_structure(tmp_path):
    for name, data in (("1ABC.cif", mmcif()), ("1ABC.pdb", PDB)):
        plain, packed = tmp_path / name, tmp_path / (name + ".gz")
        plain.write_bytes(data)
        packed.write_bytes(gzip.compress(data))
        for load in (reader.parse_structure, load_structure):
            a, b = load(plain), load(packed)
            assert a.id == b.id == "1ABC"
            assert [x.get_full_id() for x in a.get_atoms()] == [x.get_full_id() for x in b.get_atoms()]
            assert np.array_equal([x.coord for x in a.get_atoms()], [x.coord for x in b.get_atoms()])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["1ABC.cif", "1ABC.cif.gz", "1ABC.pdb", "1ABC.pdb.gz"]


def test_only_optional_atom_columns_are_defaulted(tmp_path):
    path = tmp_path / "1ABC.cif.gz"
    full = mmcif()
    no_icode = full.replace(b"_atom_site.pdbx_PDB_ins_code\n", b"").replace(b" ? ", b" ")
    unknown_b = full.replace(b"1.00 20.00 1 B", b"1.00 ? 1 B")
    path.write_bytes(gzip.compress(full))
    expected = [(a.get_full_id(), tuple(a.coord)) for a in reader.parse_structure(path).get_atoms()]
    for data, column in ((no_icode, "pdbx_PDB_ins_code"), (unknown_b, "B_iso_or_equiv"),
                         (full.replace(b"1.00 20.00 1 B", b"? 20.00 1 B"), "occupancy")):
        path.write_bytes(gzip.compress(data))
        structure = reader.parse_structure(path)
        assert structure.xtra["defaulted"] == [f"_atom_site.{column}"]
        assert [(a.get_full_id(), tuple(a.coord)) for a in structure.get_atoms()] == expected
    path.write_bytes(gzip.compress(no_icode.replace(b"4.000 0.000", b"? 0.000")))
    with pytest.raises((ValueError, PDBConstructionException)):
        reader.parse_structure(path)


def test_text_is_utf8_and_compression_is_detected_from_content(tmp_path):
    path = tmp_path / "1ABC.cif"
    path.write_bytes(gzip.compress(mmcif()))
    with reader.open_text(path) as handle:
        assert "José" in handle.read()


def test_pipeline_refuses_categories_it_cannot_interpret():
    config = load_config()
    assert config.pipeline_input("lock_features") == config.dataset("legacy_dna").path
    assert config.pipeline_input("lock_features", "protein_dna") == config.dataset("protein_dna").path
    for value in ("protein_protein", config.dataset("protein_rna").path):
        with pytest.raises(ValueError, match="cannot interpret"):
            config.pipeline_input("lock_features", value)
    with pytest.raises(ValueError, match="cannot interpret"):
        config.pipeline_input("extract_dna", "protein_dna_rna")
    assert config.pipeline_input("lock_features", "some/dir").name == "dir"


def test_legacy_files_parse_as_before():
    from Bio.PDB.MMCIFParser import MMCIFParser

    folder = load_config().dataset("legacy_dna").path
    if not folder.is_dir():
        pytest.skip("local raw archive is absent")
    for path in sorted(folder.glob("*.cif"), key=lambda p: p.stat().st_size)[:5]:
        old, new = MMCIFParser(QUIET=True).get_structure("x", str(path)), reader.parse_structure(path, "x")
        assert [a.get_full_id() for a in old.get_atoms()] == [a.get_full_id() for a in new.get_atoms()]
        assert np.array_equal([a.coord for a in old.get_atoms()], [a.coord for a in new.get_atoms()])
