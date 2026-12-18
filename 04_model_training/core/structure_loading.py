from __future__ import annotations

from pathlib import Path

import numpy as np
from Bio.PDB.Chain import Chain
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.MMCIFParser import FastMMCIFParser, MMCIFParser
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue
from Bio.PDB.Structure import Structure
from Bio.PDB.Atom import Atom

from scripts.archive.reader import is_structure_file, open_text, parse_structure, structure_format, structure_id


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x) for x in value]
    return [str(value)]


def _clean_scalar(value: str) -> str:
    text = str(value).strip()
    if text in {"?", ".", "None", "none", "nan", "NaN"}:
        return ""
    return text


def _pick_atom_site_column(data: dict, *names: str) -> list[str]:
    for name in names:
        values = _as_list(data.get(name))
        if values:
            return values
    return []


def _parse_int(text: str, default: int) -> int:
    try:
        return int(str(text).strip())
    except Exception:
        try:
            return int(float(str(text).strip()))
        except Exception:
            return default


def _parse_float(text: str, default: float) -> float:
    try:
        return float(str(text).strip())
    except Exception:
        return default


def _load_structure_from_mmcif_dict(path: Path):
    with open_text(path) as handle:
        data = MMCIF2Dict(handle)
    x = _pick_atom_site_column(data, "_atom_site.Cartn_x")
    y = _pick_atom_site_column(data, "_atom_site.Cartn_y")
    z = _pick_atom_site_column(data, "_atom_site.Cartn_z")
    atom_names = _pick_atom_site_column(data, "_atom_site.auth_atom_id", "_atom_site.label_atom_id")
    resnames = _pick_atom_site_column(data, "_atom_site.auth_comp_id", "_atom_site.label_comp_id")
    chain_ids = _pick_atom_site_column(data, "_atom_site.auth_asym_id", "_atom_site.label_asym_id")
    seq_ids = _pick_atom_site_column(data, "_atom_site.auth_seq_id", "_atom_site.label_seq_id")
    if not (x and y and z and atom_names and resnames and chain_ids and seq_ids):
        raise ValueError(f"mmCIF fallback parse failed for {path.name}: missing required _atom_site columns")

    group_pdb = _pick_atom_site_column(data, "_atom_site.group_PDB")
    alt_ids = _pick_atom_site_column(data, "_atom_site.label_alt_id")
    ins_codes = _pick_atom_site_column(data, "_atom_site.pdbx_PDB_ins_code")
    occupancies = _pick_atom_site_column(data, "_atom_site.occupancy")
    bfactors = _pick_atom_site_column(data, "_atom_site.B_iso_or_equiv")
    elements = _pick_atom_site_column(data, "_atom_site.type_symbol")
    model_nums = _pick_atom_site_column(data, "_atom_site.pdbx_PDB_model_num")
    serials = _pick_atom_site_column(data, "_atom_site.id")

    length = min(len(x), len(y), len(z), len(atom_names), len(resnames), len(chain_ids), len(seq_ids))
    structure = Structure(structure_id(path))
    model_cache: dict[int, Model] = {}
    chain_cache: dict[tuple[int, str], Chain] = {}
    residue_cache: dict[tuple[int, str, tuple[str, int, str]], Residue] = {}

    for idx in range(length):
        model_id = _parse_int(model_nums[idx], 1) - 1 if idx < len(model_nums) else 0
        model = model_cache.get(model_id)
        if model is None:
            model = Model(model_id)
            structure.add(model)
            model_cache[model_id] = model

        chain_id = _clean_scalar(chain_ids[idx]) or "A"
        chain_key = (model_id, chain_id)
        chain = chain_cache.get(chain_key)
        if chain is None:
            chain = Chain(chain_id)
            model.add(chain)
            chain_cache[chain_key] = chain

        resname = (_clean_scalar(resnames[idx]) or "UNK").upper()
        resseq = _parse_int(seq_ids[idx], idx + 1)
        icode = _clean_scalar(ins_codes[idx]) if idx < len(ins_codes) else ""
        group = _clean_scalar(group_pdb[idx]).upper() if idx < len(group_pdb) else "ATOM"
        if group == "HETATM":
            hetflag = "W" if resname in {"HOH", "WAT"} else f"H_{resname}"
        else:
            hetflag = " "
        residue_id = (hetflag, resseq, icode or " ")
        residue_key = (model_id, chain_id, residue_id)
        residue = residue_cache.get(residue_key)
        if residue is None:
            residue = Residue(residue_id, resname, "")
            chain.add(residue)
            residue_cache[residue_key] = residue

        atom_name = _clean_scalar(atom_names[idx]) or f"X{idx + 1}"
        altloc = _clean_scalar(alt_ids[idx]) if idx < len(alt_ids) else ""
        if atom_name in residue and altloc not in {"", "A", "1"}:
            continue
        fullname = atom_name.rjust(4)[:4]
        atom = Atom(
            name=atom_name,
            coord=np.array(
                [
                    _parse_float(x[idx], 0.0),
                    _parse_float(y[idx], 0.0),
                    _parse_float(z[idx], 0.0),
                ],
                dtype=np.float32,
            ),
            bfactor=_parse_float(bfactors[idx], 0.0) if idx < len(bfactors) else 0.0,
            occupancy=_parse_float(occupancies[idx], 1.0) if idx < len(occupancies) else 1.0,
            altloc=(altloc[:1] or " "),
            fullname=fullname,
            serial_number=_parse_int(serials[idx], idx + 1) if idx < len(serials) else idx + 1,
            element=(_clean_scalar(elements[idx])[:2].strip().upper() if idx < len(elements) else ""),
        )
        if atom_name in residue:
            del residue[atom_name]
        residue.add(atom)

    if not model_cache:
        raise ValueError(f"mmCIF fallback parse failed for {path.name}: no atoms recovered")
    return structure


def load_structure(path: Path):
    path = Path(path)
    fmt = structure_format(path) if is_structure_file(path) else ""
    if fmt == "pdb":
        return parse_structure(path)
    parser_errors: list[Exception] = []
    for parser_cls in (MMCIFParser, FastMMCIFParser):
        try:
            return parse_structure(path, parser=parser_cls(QUIET=True))
        except Exception as exc:
            parser_errors.append(exc)
    if fmt == "mmcif":
        try:
            return _load_structure_from_mmcif_dict(path)
        except Exception as exc:
            parser_errors.append(exc)
    details = " | ".join(f"{type(err).__name__}: {err}" for err in parser_errors)
    raise ValueError(f"Failed to parse structure {path}: {details}")
