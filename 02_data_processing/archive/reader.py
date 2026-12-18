"""One way to name, find, open and parse .cif, .cif.gz, .pdb and .pdb.gz files.

Path.suffix and Path.stem are wrong for "1ABC.cif.gz" (".gz", "1ABC.cif"), so raw files
must go through these helpers. Compressed files are streamed, never unpacked to disk.
"""
from __future__ import annotations

import gzip
import io
from pathlib import Path
import warnings

# In order of preference when one entry is present in several formats.
EXTENSIONS = {".pdb": "pdb", ".cif": "mmcif", ".mmcif": "mmcif",
              ".pdb.gz": "pdb", ".cif.gz": "mmcif", ".mmcif.gz": "mmcif"}
GZIP_MAGIC = b"\x1f\x8b"


def _extension(path) -> str:
    name = Path(path).name.lower()
    matches = [ext for ext in EXTENSIONS if name.endswith(ext)]
    return max(matches, key=len, default="")


def is_structure_file(path) -> bool:
    return bool(_extension(path))


def structure_format(path) -> str:
    """"mmcif" or "pdb"."""
    ext = _extension(path)
    if not ext:
        raise ValueError(f"Not a supported structure file: {path}")
    return EXTENSIONS[ext]


def is_mmcif(path) -> bool:
    return structure_format(path) == "mmcif"


def structure_id(path) -> str:
    """File name without its structure extension; case is preserved."""
    name = Path(path).name
    ext = _extension(path)
    return name[:-len(ext)] if ext else Path(path).stem


def open_binary(path):
    """Decompressed bytes. Compression is recognised from content, not from the name."""
    stream = open(path, "rb")
    try:
        compressed = stream.peek(2)[:2] == GZIP_MAGIC
    except BaseException:
        stream.close()
        raise
    if not compressed:
        return stream
    stream.close()
    return gzip.open(path, "rb")


def open_text(path):
    """Text stream, always UTF-8: the Windows locale encoding (cp950) corrupts author names."""
    return io.TextIOWrapper(open_binary(path), encoding="utf-8")


def iter_structure_files(directory, formats=("mmcif", "pdb")) -> list[Path]:
    """Sorted structure files of a directory, one per entry."""
    found: dict[str, Path] = {}
    rank = list(EXTENSIONS)
    for path in Path(directory).iterdir():
        ext = _extension(path)
        if not ext or EXTENSIONS[ext] not in formats or not path.is_file():
            continue
        key = structure_id(path).upper()
        if key not in found or rank.index(ext) < rank.index(_extension(found[key])):
            found[key] = path
    return sorted(found.values())


def find_structure(directory, name: str) -> Path | None:
    """The file of one entry in any supported format."""
    for ext in EXTENSIONS:
        path = Path(directory) / f"{name}{ext}"
        if path.is_file():
            return path
    return None


def parse_structure(path, name: str | None = None, parser=None):
    """Biopython structure from any supported file.

    Integrative (PDB-IHM) entries may lack insertion codes, B factors or occupancies, which
    Biopython rejects although all are optional. Only these are then defaulted (none, 0.0 and
    1.0), and `structure.xtra["defaulted"]` names them. Everything else stays an error.
    """
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    from Bio.PDB.MMCIFParser import MMCIFParser
    from Bio.PDB.PDBExceptions import PDBConstructionException
    from Bio.PDB.PDBParser import PDBParser

    if parser is None:
        parser = (MMCIFParser if is_mmcif(path) else PDBParser)(QUIET=True)
    name = name or structure_id(path)
    try:
        with open_text(path) as handle:
            return parser.get_structure(name, handle)
    except (KeyError, PDBConstructionException):
        if not isinstance(parser, MMCIFParser):
            raise
        with open_text(path) as handle:
            data = MMCIF2Dict(handle)
        rows, defaulted = len(data.get("_atom_site.Cartn_x", [])), []
        for column, default in (("_atom_site.pdbx_PDB_ins_code", "?"), ("_atom_site.B_iso_or_equiv", "0.0"),
                                ("_atom_site.occupancy", "1.0")):
            values = data.get(column, [None] * rows)
            unknown = (None,) if default == "?" else (None, "?", ".")
            if any(v in unknown for v in values):
                data[column] = [default if v in unknown else v for v in values]
                defaulted.append(column)
        if not defaulted:
            raise
        parser._mmcif_dict = data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore" if parser.QUIET else "default")
            parser._build_structure(name)
        structure = parser._structure_builder.get_structure()
        structure.xtra["defaulted"] = defaulted
        if "_atom_site.auth_seq_id" not in data:
            # Biopython skips ligand atoms that have no residue number at all.
            structure.xtra["unnumbered_atoms"] = data["_atom_site.label_seq_id"].count(".")
        return structure
