import gzip

import pytest

from scripts.archive.config import ArchiveConfig, Dataset

# "José" has bytes that the Windows cp950 locale cannot decode. The HETATM names cover quoted
# values; the sequence contains lines that look like separators inside a text field.
MMCIF = """\
data_{id}
#
_entry.id   {id}
#
loop_
_audit_author.name
_audit_author.pdbx_ordinal
'José, A.' 1
#
loop_
_pdbx_audit_revision_history.ordinal
_pdbx_audit_revision_history.data_content_type
_pdbx_audit_revision_history.major_revision
_pdbx_audit_revision_history.minor_revision
_pdbx_audit_revision_history.revision_date
1 'Structure model' 1 0 2001-02-03
2 'Structure model' 1 10 2024-05-06
3 'EM metadata' 9 9 2025-01-01
4 'Structure model' 1 9 2023-01-01
#
_exptl.entry_id   {id}
_exptl.method     'X-RAY DIFFRACTION'
#
loop_
_entity_poly.entity_id
_entity_poly.type
_entity_poly.pdbx_seq_one_letter_code
1 'polypeptide(L)' A
2 {nucleic}
;A
# not a separator
;
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 ? 0.000 0.000 0.000 1.00 20.00 1 AA 1
ATOM 2 C CA . ALA A 1 ? 1.000 0.000 0.000 1.00 20.00 1 AA 1
ATOM 3 P P . {residue} B 1 ? 4.000 0.000 0.000 1.00 20.00 1 B 1
ATOM 4 O "O5'" . {residue} B 1 ? 5.000 0.000 0.000 1.00 20.00 1 B 1
HETATM 5 C 'C 1' . LIG C . ? 9.000 0.000 0.000 1.00 20.00 2 B 1
#
"""


def mmcif(entry="1ABC", nucleic="polydeoxyribonucleotide", residue="DA") -> bytes:
    return MMCIF.format(id=entry, nucleic=nucleic, residue=residue).encode("utf-8")


@pytest.fixture
def archive(tmp_path):
    """A small archive with a plain, a DNA and an RNA dataset."""
    folders = {name: tmp_path / name for name in ("legacy", "dna", "rna")}
    for folder in folders.values():
        folder.mkdir()
    (folders["legacy"] / "1ABC.cif").write_bytes(mmcif().replace(b"\n", b"\r\n"))
    for entry in ("1ABC", "2ABC", "3ABC"):
        (folders["dna"] / f"{entry}.cif.gz").write_bytes(gzip.compress(mmcif(entry)))
    (folders["rna"] / "4ABC.cif.gz").write_bytes(gzip.compress(mmcif("4ABC", "polyribonucleotide", "A")))
    config_file = tmp_path / "archive.toml"
    config_file.write_text("", encoding="utf-8")
    return ArchiveConfig(
        config_file, tmp_path / "index" / "registry.sqlite3", tmp_path / "reports", tmp_path,
        {"legacy": Dataset("legacy", folders["legacy"]),
         "dna": Dataset("dna", folders["dna"], "test", 3, {"protein": [1, -1], "dna": [1, -1], "rna": [0, 0]}),
         "rna": Dataset("rna", folders["rna"], "test", 1, {"protein": [1, -1], "dna": [0, 0], "rna": [1, -1]})},
        {"lock_features": ["legacy", "dna"]},
        {"workers": 2, "retries": 1, "backoff_seconds": 0.01, "commit_every": 1, "parse_workers": 1, "parse_max_mb": 50})
