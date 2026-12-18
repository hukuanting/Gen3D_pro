"""Validate one raw mmCIF file in a single streaming pass.

The whole file is read once: compressed bytes are hashed, gzip CRC and length are checked by
the decompressor, identifiers are compared with the file name and every atom row is checked for
the declared number of values (mmCIF allows one row to continue on the next line). This is far cheaper than building a structure object, so it can run
on the complete archive. `parse_file` is the expensive complement: a full Biopython parse.
"""
from __future__ import annotations

import gzip
import hashlib
import io
from pathlib import Path
import re
import zlib

from scripts.archive.reader import GZIP_MAGIC, parse_structure, structure_id

# Increase when the checks change, so that earlier results are recomputed.
SCANNER_VERSION = 2
CHUNK = 1 << 20
PDB_ID = re.compile(r"[0-9][A-Z0-9]{3}|PDB_[0-9A-Z]{8}")
WANTED = {b"_entry", b"_entity_poly", b"_pdbx_audit_revision_history", b"_exptl", b"_struct"}
# One mmCIF value: a quote only closes when whitespace follows it.
TOKEN = re.compile(rb"""'(?:[^']|'(?=\S))*'(?=\s|$)|"(?:[^"]|"(?=\S))*"(?=\s|$)|\S+""")
CORRUPT = (gzip.BadGzipFile, zlib.error, EOFError)


class _HashingFile(io.RawIOBase):
    """Read-only file that hashes exactly the bytes handed to the decompressor."""

    def __init__(self, path):
        self.file = open(path, "rb")
        self.sha256 = hashlib.sha256()
        self.size = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        count = self.file.readinto(buffer)
        self.sha256.update(memoryview(buffer)[:count])
        self.size += count
        return count

    def close(self):
        self.file.close()
        super().close()


class _Scan:
    """Line-level state machine over the mmCIF text."""

    def __init__(self):
        self.blocks: list[str] = []
        self.categories: dict[bytes, list[bytes]] = {}
        self.seen: set[bytes] = set()
        self.columns = self.atom_rows = self.malformed_rows = 0
        self.carried = 0  # values of an atom row that continues on the next line
        self.in_text = self.in_atoms = False
        self.category: bytes | None = None
        self.pending: list[bytes] = []
        self.last = b""

    def feed(self, lines):
        for line in lines:
            if self.in_atoms:
                if line and not line.startswith((b"#", b"_", b"loop_", b"data_")):
                    count = len(line.split())
                    if count != self.columns:
                        count = len(TOKEN.findall(line))
                    count += self.carried
                    self.carried = 0
                    if count == self.columns:
                        self.atom_rows += 1
                    elif count < self.columns:
                        self.carried = count
                    else:
                        self.malformed_rows += 1
                    continue
                self.end_atoms()
            if line.startswith(b";"):
                self.in_text = not self.in_text
                self._keep(line)
            elif self.in_text:
                self._keep(line)
            elif line.startswith(b"#"):
                self._start_category(None)
            elif line.startswith(b"data_"):
                self.blocks.append(line[5:].strip().decode("utf-8", "replace"))
                self._start_category(None)
            elif line.startswith(b"loop_"):
                self._start_category(None)
                self.pending = [line]
            else:
                if line.startswith(b"_"):
                    category = line.split(b".", 1)[0]
                    if category != self.category:
                        self.seen.add(category)
                        pending = self.pending
                        self._start_category(category)
                        for item in pending:
                            self._keep(item)
                    if category == b"_atom_site":
                        self.columns += 1
                elif self.category == b"_atom_site" and line.strip():
                    self.in_atoms = True
                    self.feed([line])
                    continue
                self._keep(line)
        for line in reversed(lines):
            if line.strip():
                self.last = line.strip()
                break

    def end_atoms(self):
        self.malformed_rows += bool(self.carried)
        self.in_atoms, self.carried = False, 0

    def _start_category(self, category):
        self.category, self.pending = category, []

    def _keep(self, line):
        if self.category in WANTED:
            self.categories.setdefault(self.category, []).append(line)

    def values(self, category: bytes) -> dict[str, list[str]]:
        lines = self.categories.get(category)
        if not lines:
            return {}
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict

        text = b"\n".join([b"data_x", *lines, b""]).decode("utf-8", "replace")
        prefix = category.decode() + "."
        return {k[len(prefix):]: v for k, v in MMCIF2Dict(io.StringIO(text)).items() if k.startswith(prefix)}


def polymer_counts(types) -> dict[str, int]:
    """Count polymer entities by class from _entity_poly.type."""
    counts = {"protein": 0, "dna": 0, "rna": 0, "hybrid": 0, "other": 0}
    for value in types:
        text = value.lower()
        if "polypeptide" in text:
            kind = "protein"
        elif "hybrid" in text:
            kind = "hybrid"
        elif text == "polydeoxyribonucleotide":
            kind = "dna"
        elif text == "polyribonucleotide":
            kind = "rna"
        else:
            kind = "other"
        counts[kind] += 1
    return counts


def inspect_file(path, expected: dict | None = None) -> dict:
    """Integrity record of one file.

    Content problems are returned in `errors` / `warnings` as {code: detail}. Operating-system
    errors are raised, because retrying them can help.
    """
    path = Path(path)
    before = path.stat()
    name = structure_id(path).upper()
    errors: dict[str, str] = {}
    warnings: dict[str, str] = {}
    scan, content, content_bytes, tail = _Scan(), hashlib.sha256(), 0, b""
    raw = _HashingFile(path)
    with raw:
        buffered = io.BufferedReader(raw, CHUNK)
        compressed = buffered.peek(2)[:2] == GZIP_MAGIC
        if path.name.lower().endswith(".gz") != compressed:
            errors["compression_mismatch"] = "file name and content disagree about gzip"
        stream = gzip.GzipFile(fileobj=buffered, mode="rb") if compressed else buffered
        try:
            while True:
                chunk = stream.read(CHUNK)
                content_bytes += len(chunk)
                block = tail + chunk
                cut = block.rfind(b"\n") + 1 if chunk else len(block)
                block, tail = block[:cut], block[cut:]
                block = block.replace(b"\r\n", b"\n")
                content.update(block)
                if not block.isascii() and "encoding" not in errors:
                    try:
                        block.decode("utf-8")
                    except UnicodeDecodeError as exc:
                        errors["encoding"] = str(exc)
                scan.feed(block.removesuffix(b"\n").split(b"\n") if block else [])
                if not chunk:
                    break
        except CORRUPT as exc:
            errors["corrupt_gzip"] = f"{type(exc).__name__}: {exc}"
            while buffered.read(CHUNK):  # finish the hash of the damaged file
                pass
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or raw.size != after.st_size:
        raise OSError(f"File changed while it was being read: {path}")

    entry = (scan.values(b"_entry").get("id") or [""])[0]
    if not PDB_ID.fullmatch(name):
        errors["invalid_id"] = f"file name {name!r} is not a PDB ID"
    if len(scan.blocks) != 1:
        errors["data_blocks"] = f"expected one data block, found {len(scan.blocks)}"
    found = {"data block": scan.blocks[0] if scan.blocks else "", "_entry.id": entry}
    wrong = {k: v for k, v in found.items() if v.upper() != name}
    if wrong:
        errors["id_mismatch"] = f"file {name}; " + "; ".join(f"{k} {v!r}" for k, v in wrong.items())
    scan.end_atoms()
    if not scan.atom_rows and b"_ihm_sphere_obj_site" in scan.seen:
        warnings["coarse_grained"] = "integrative model made of spheres; it has no atom coordinates"
    elif not scan.atom_rows:
        errors["no_atoms"] = "no _atom_site rows"
    if scan.malformed_rows:
        errors["malformed_atoms"] = f"{scan.malformed_rows} _atom_site rows do not have {scan.columns} values"
    if scan.in_text or scan.last != b"#":
        errors["truncated"] = f"file ends with {scan.last[:60]!r}"

    if "corrupt_gzip" in errors:  # everything else is a consequence of the damage
        errors = {"corrupt_gzip": errors["corrupt_gzip"]}

    polymers = scan.values(b"_entity_poly").get("type", [])
    counts = polymer_counts(polymers)
    for kind, (low, high) in (expected or {}).items():
        if counts[kind] < low or (high >= 0 and counts[kind] > high):
            warnings["composition"] = ", ".join(f"{k}={v}" for k, v in counts.items())
    history = scan.values(b"_pdbx_audit_revision_history")
    revisions = [(int(major), int(minor), date) for kind, major, minor, date in zip(
        history.get("data_content_type", []), history.get("major_revision", []),
        history.get("minor_revision", []), history.get("revision_date", [])) if kind == "Structure model"]
    if not revisions:
        warnings["no_revision"] = "no structure-model revision history"
    # Integrative (PDB-IHM) entries have no _exptl category.
    method = scan.values(b"_exptl").get("method") or scan.values(b"_struct").get(
        "pdbx_structure_determination_methodology", [])
    major, minor, date = max(revisions, default=(None, None, None))
    return {
        "pdb_id": name, "size": raw.size, "mtime_ns": after.st_mtime_ns, "sha256": raw.sha256.hexdigest(),
        # Line endings are normalised, so a .cif and a .cif.gz of the same release match.
        "content_sha256": None if "corrupt_gzip" in errors else content.hexdigest(),
        "content_bytes": content_bytes, "entry_id": entry, "atom_rows": scan.atom_rows,
        "revision": None if major is None else f"{major}.{minor}", "revision_date": date,
        "release_date": min((r[2] for r in revisions), default=None),
        "method": "; ".join(method),
        **{f"n_{k}": v for k, v in counts.items()},
        "errors": errors, "warnings": warnings,
    }


def parse_file(path) -> dict:
    """Full parse with the reader used by the pipelines."""
    structure = parse_structure(path)
    models = list(structure)
    # Alternate locations and all models are counted, so this is comparable with atom_rows.
    atoms = sum(len(residue.get_unpacked_list()) for model in models for chain in model
                for residue in chain.get_unpacked_list())
    if not atoms:
        raise ValueError("parsed structure has no atoms")
    return {"models": len(models), "chains": len(models[0]), "atoms": atoms,
            "defaulted": structure.xtra.get("defaulted", []),
            "unnumbered_atoms": structure.xtra.get("unnumbered_atoms", 0)}
