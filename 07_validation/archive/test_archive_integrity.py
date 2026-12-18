import gzip
from hashlib import sha256

import pytest

from conftest import mmcif
from scripts.archive.integrity import inspect_file, parse_file, polymer_counts

DNA = {"protein": [1, -1], "dna": [1, -1], "rna": [0, 0]}


def check(tmp_path, data, name="1ABC.cif.gz", compress=True):
    path = tmp_path / name
    path.write_bytes(gzip.compress(data) if compress else data)
    return inspect_file(path, DNA)


def test_valid_file(tmp_path):
    record = check(tmp_path, mmcif())
    assert record["errors"] == record["warnings"] == {}
    assert record["sha256"] == sha256((tmp_path / "1ABC.cif.gz").read_bytes()).hexdigest()
    assert record["content_sha256"] == sha256(mmcif()).hexdigest()
    assert (record["revision"], record["revision_date"], record["release_date"]) == ("1.10", "2024-05-06", "2001-02-03")
    assert (record["atom_rows"], record["n_protein"], record["n_dna"], record["n_rna"]) == (5, 1, 1, 0)
    assert record["method"] == "X-RAY DIFFRACTION"


def test_line_endings_do_not_change_the_content_hash(tmp_path):
    windows = check(tmp_path, mmcif().replace(b"\n", b"\r\n"), "1ABC.cif", compress=False)
    assert windows["errors"] == {} and windows["content_sha256"] == sha256(mmcif()).hexdigest()


@pytest.mark.parametrize("data,code", [
    (mmcif("2ABC"), "id_mismatch"),
    (mmcif().replace(b"_entry.id   1ABC", b"_entry.id   9XYZ"), "id_mismatch"),
    (mmcif() + mmcif(), "data_blocks"),
    (mmcif().split(b"ATOM 1")[0], "no_atoms"),
    (mmcif().replace(b"1.000 0.000 0.000 1.00 20.00 1 AA 1", b"1.000 0.000"), "malformed_atoms"),
    (mmcif()[:-40], "truncated"),
    (mmcif().replace("José".encode(), b"Jos\xe9"), "encoding"),
    (b"<html>rate limited</html>\n", "no_atoms"),
    (b"", "no_atoms"),
])
def test_bad_content_is_reported(tmp_path, data, code):
    assert code in check(tmp_path, data)["errors"]


@pytest.mark.parametrize("damage", [
    lambda b: b[:-20], lambda b: b[:40] + bytes([b[40] ^ 255]) + b[41:], lambda b: b[:-5] + b"\0" + b[-4:],
    lambda b: b + b"trailing"])
def test_damaged_gzip_is_reported(tmp_path, damage):
    path = tmp_path / "1ABC.cif.gz"
    path.write_bytes(damage(gzip.compress(mmcif())))
    record = inspect_file(path, DNA)
    assert "corrupt_gzip" in record["errors"] and record["content_sha256"] is None
    assert record["sha256"] == sha256(path.read_bytes()).hexdigest()


def test_rows_may_continue_on_the_next_line(tmp_path):
    wrapped = mmcif().replace(b"4.000 0.000 0.000 1.00", b"4.000 0.000\n0.000 1.00")
    assert wrapped != mmcif()
    record = check(tmp_path, wrapped)
    assert record["errors"] == {} and record["atom_rows"] == 5
    assert parse_file(tmp_path / "1ABC.cif.gz")["atoms"] == 5


def test_coarse_grained_model_is_a_warning(tmp_path):
    spheres = b"loop_\n_ihm_sphere_obj_site.id\n_ihm_sphere_obj_site.Cartn_x\n1 2.0\n#\n"
    head = mmcif().split(b"loop_\n_atom_site.")[0].replace(
        b"_exptl.entry_id   1ABC\n_exptl.method     'X-RAY DIFFRACTION'",
        b"_struct.entry_id 1ABC\n_struct.pdbx_structure_determination_methodology integrative")
    record = check(tmp_path, head + spheres)
    assert record["errors"] == {} and list(record["warnings"]) == ["coarse_grained"]
    assert (record["atom_rows"], record["method"]) == (0, "integrative")


def test_wrong_name_extension_and_category(tmp_path):
    assert "compression_mismatch" in check(tmp_path, mmcif(), compress=False)["errors"]
    assert "invalid_id" in check(tmp_path, mmcif("ABCD"), "ABCD.cif.gz")["errors"]
    rna = check(tmp_path, mmcif("4ABC", "polyribonucleotide"), "4ABC.cif.gz")
    assert rna["errors"] == {} and "composition" in rna["warnings"]


def test_polymer_classes():
    types = ["polypeptide(L)", "polypeptide(D)", "polydeoxyribonucleotide", "polyribonucleotide",
             "polydeoxyribonucleotide/polyribonucleotide hybrid", "peptide nucleic acid"]
    assert polymer_counts(types) == {"protein": 2, "dna": 1, "rna": 1, "hybrid": 1, "other": 1}
