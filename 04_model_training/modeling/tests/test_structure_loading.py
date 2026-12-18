from __future__ import annotations

import unittest
from pathlib import Path
import shutil

from scripts.data_prep import build_finetune_feature_dataset as bffd
from scripts.modeling.inference.design_pipeline import _extract_complex_dna_sequences


PDB_TEXT = """\
ATOM      1  N   ALA A   1      11.104  13.207  12.011  1.00 20.00           N
ATOM      2  CA  ALA A   1      12.560  13.207  12.011  1.00 20.00           C
ATOM      3  C   ALA A   1      13.000  14.607  12.411  1.00 20.00           C
ATOM      4  O   ALA A   1      12.400  15.607  12.111  1.00 20.00           O
ATOM      5  P    DA B   1      15.000  13.000  11.000  1.00 20.00           P
ATOM      6  OP1  DA B   1      16.000  13.000  11.000  1.00 20.00           O
TER
END
"""


MMCIF_NO_ATOM_ID = """\
data_test
#
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM N N . ALA A 1 ? 0.000 0.000 0.000 1.00 20.00 1
ATOM C CA . ALA A 1 ? 1.000 0.000 0.000 1.00 20.00 1
ATOM C C . ALA A 1 ? 1.500 1.000 0.000 1.00 20.00 1
ATOM O O . ALA A 1 ? 1.500 2.000 0.000 1.00 20.00 1
ATOM P P . DA B 1 ? 4.000 0.000 0.000 1.00 20.00 1
ATOM O OP1 . DA B 1 ? 5.000 0.000 0.000 1.00 20.00 1
#
"""


class TestStructureLoading(unittest.TestCase):
    def _make_tmpdir(self, name: str) -> Path:
        root = Path(__file__).resolve().parent / "_tmp_structure_loading"
        path = root / name
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: shutil.rmtree(path, ignore_errors=True))
        return path

    def test_load_structure_supports_pdb(self):
        tmpdir = self._make_tmpdir("pdb")
        path = tmpdir / "toy.pdb"
        path.write_text(PDB_TEXT, encoding="utf-8")
        structure = bffd._load_structure(path)
        model = next(structure.get_models())
        chain_ids = [str(chain.id) for chain in model.get_chains()]
        self.assertEqual(chain_ids, ["A", "B"])

    def test_load_structure_supports_mmcif_without_atom_site_id(self):
        tmpdir = self._make_tmpdir("mmcif")
        path = tmpdir / "toy.cif"
        path.write_text(MMCIF_NO_ATOM_ID, encoding="utf-8")
        structure = bffd._load_structure(path)
        model = next(structure.get_models())
        chain_ids = [str(chain.id) for chain in model.get_chains()]
        self.assertEqual(chain_ids, ["A", "B"])
        dna = _extract_complex_dna_sequences(path)
        self.assertEqual(len(dna), 1)
        self.assertEqual(dna[0]["dna_chain_id"], "B")
        self.assertEqual(dna[0]["sequence"], "A")


if __name__ == "__main__":
    unittest.main()
