"""Offline molecular-structure parsing and Plotly visualisation.

The viewer intentionally renders residue-level traces rather than claiming to be
an atomistic molecular surface.  It is fast enough for an exhibition laptop,
works without a network connection, and keeps site annotations traceable to the
uploaded PDB/mmCIF residue identifiers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import re
from typing import Iterable, Mapping

import numpy as np
import plotly.graph_objects as go
from Bio.Align import PairwiseAligner
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.Polypeptide import is_aa, protein_letters_3to1_extended


NUCLEIC_RESIDUES = {
    "A", "C", "G", "T", "U", "I",
    "DA", "DC", "DG", "DT", "DU", "DI",
    "ADE", "CYT", "GUA", "THY", "URA",
}

CHAIN_COLOURS = (
    "#173F5F",
    "#2A9D8F",
    "#457B9D",
    "#6D597A",
    "#3A7D44",
    "#8D6E63",
    "#5C6BC0",
)


@dataclass(frozen=True)
class ResiduePoint:
    key: str
    chain: str
    number: int
    insertion_code: str
    name: str
    polymer: str
    coord: tuple[float, float, float]
    b_factor: float
    atom_count: int


@dataclass(frozen=True)
class StructureData:
    source_name: str
    residues: tuple[ResiduePoint, ...]
    atom_count: int
    model_count: int

    @property
    def chains(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(r.chain for r in self.residues))

    @property
    def protein_residues(self) -> tuple[ResiduePoint, ...]:
        return tuple(r for r in self.residues if r.polymer == "protein")

    @property
    def nucleic_residues(self) -> tuple[ResiduePoint, ...]:
        return tuple(r for r in self.residues if r.polymer == "nucleic")


@dataclass(frozen=True)
class ProteinChainMatch:
    source_chain: str
    target_chain: str
    identity: float
    source_coverage: float
    target_coverage: float


def _structure_parser(path: Path):
    suffix = path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        return MMCIFParser(QUIET=True)
    if suffix in {".pdb", ".ent"}:
        return PDBParser(QUIET=True)
    raise ValueError(f"不支援的結構格式：{suffix or 'unknown'}")


def _polymer_type(residue) -> str:
    name = residue.get_resname().strip().upper()
    if is_aa(residue, standard=False):
        return "protein"
    if name in NUCLEIC_RESIDUES:
        return "nucleic"
    return "other"


def _representative_coord(residue, polymer: str) -> tuple[float, float, float]:
    preferred = ("CA",) if polymer == "protein" else ("P", "C4'", "C4*", "C1'", "C1*")
    for atom_name in preferred:
        if atom_name in residue:
            coord = residue[atom_name].coord
            return tuple(float(v) for v in coord)
    coords = np.asarray([atom.coord for atom in residue.get_atoms()], dtype=float)
    if coords.size == 0:
        return (math.nan, math.nan, math.nan)
    return tuple(float(v) for v in coords.mean(axis=0))


def load_structure(path: str | Path) -> StructureData:
    """Load the first coordinate model while retaining auditable residue IDs."""

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    structure = _structure_parser(source).get_structure(source.stem, str(source))
    models = list(structure.get_models())
    if not models:
        raise ValueError("結構檔不含可讀取的 coordinate model。")

    records: list[ResiduePoint] = []
    atom_count = 0
    for chain in models[0]:
        chain_id = str(chain.id).strip() or "_"
        for residue in chain:
            atoms = list(residue.get_atoms())
            if not atoms:
                continue
            atom_count += len(atoms)
            polymer = _polymer_type(residue)
            number = int(residue.id[1])
            insertion = str(residue.id[2]).strip()
            key = f"{chain_id}:{number}{insertion}"
            coord = _representative_coord(residue, polymer)
            b_factor = float(np.mean([atom.get_bfactor() for atom in atoms]))
            records.append(
                ResiduePoint(
                    key=key,
                    chain=chain_id,
                    number=number,
                    insertion_code=insertion,
                    name=residue.get_resname().strip().upper(),
                    polymer=polymer,
                    coord=coord,
                    b_factor=b_factor,
                    atom_count=len(atoms),
                )
            )

    if not records:
        raise ValueError("結構檔不含可視化殘基。")
    return StructureData(
        source_name=source.name,
        residues=tuple(records),
        atom_count=atom_count,
        model_count=len(models),
    )


def extract_last_pdb_model(source_path: str | Path, destination_path: str | Path) -> Path:
    """Extract the final MODEL from a multi-model PDB trajectory.

    OpenMM writes every saved frame into one PDB.  Sending that entire file to a
    browser is slow and visually redundant, so the exhibition UI keeps one
    explicitly labelled final snapshot.  Single-model PDB files are copied as-is.
    """

    source = Path(source_path)
    destination = Path(destination_path)
    if not source.exists():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)

    prefix: list[str] = []
    current: list[str] = []
    final_model: list[str] = []
    inside_model = False
    saw_model = False
    with source.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("MODEL"):
                saw_model = True
                inside_model = True
                current = [line]
            elif inside_model:
                current.append(line)
                if line.startswith("ENDMDL"):
                    final_model = current
                    current = []
                    inside_model = False
            elif not saw_model and not line.startswith("END"):
                prefix.append(line)

    if saw_model:
        if current:
            final_model = current
        content = prefix + final_model
        if not content or not content[-1].startswith("END"):
            content.append("END\n")
    else:
        with source.open("r", encoding="utf-8", errors="replace") as handle:
            content = handle.readlines()

    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(content)
    return destination


def parse_residue_keys(value: str | Iterable[str] | None) -> set[str]:
    """Normalize ``A:10; B:20``-style site input to chain/residue keys."""

    if value is None:
        return set()
    tokens = re.split(r"[;,\s]+", value) if isinstance(value, str) else list(value)
    parsed: set[str] = set()
    for token in tokens:
        token = str(token).strip()
        if not token:
            continue
        match = re.match(r"^([^:]+):(-?\d+)([A-Za-z]?)", token)
        if match:
            parsed.add(f"{match.group(1).strip()}:{int(match.group(2))}{match.group(3)}")
    return parsed


def resolve_residue_selection(
    selected: Iterable[str] | None,
    typed: str | None,
    available_keys: Iterable[str],
) -> tuple[list[str], list[str]]:
    """Merge selector/text input and validate it against the loaded protein.

    The returned valid keys preserve structure order so the canonical command
    input and the 3D highlight remain deterministic.  Recognisable residue keys
    absent from the structure are returned separately for an explicit UI error.
    """

    available = list(dict.fromkeys(str(key) for key in available_keys))
    requested = parse_residue_keys(selected) | parse_residue_keys(typed)
    available_set = set(available)
    valid = [key for key in available if key in requested]
    invalid = sorted(requested - available_set)
    return valid, invalid


def best_protein_chain_match(
    source: StructureData,
    target: StructureData,
    *,
    source_chains: Iterable[str] | None = None,
) -> ProteinChainMatch | None:
    """Find the best sequence mapping from a complex chain to a pure protein.

    This mirrors the global-alignment assumptions of the design pipeline and is
    used as an early guard against uploading an unrelated pure protein.
    """

    allowed = set(source_chains) if source_chains is not None else None

    def sequences(data: StructureData, chain_filter: set[str] | None = None) -> dict[str, str]:
        grouped: dict[str, list[str]] = {}
        for residue in data.protein_residues:
            if chain_filter is not None and residue.chain not in chain_filter:
                continue
            grouped.setdefault(residue.chain, []).append(protein_letters_3to1_extended.get(residue.name, "X"))
        return {chain: "".join(letters) for chain, letters in grouped.items() if letters}

    source_sequences = sequences(source, allowed)
    target_sequences = sequences(target)
    if not source_sequences or not target_sequences:
        return None

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -2.0
    aligner.extend_gap_score = -0.5
    if hasattr(aligner, "max_number_of_alignments"):
        aligner.max_number_of_alignments = 1

    best: tuple[tuple[float, float, float, int], ProteinChainMatch] | None = None
    for source_chain, source_sequence in source_sequences.items():
        for target_chain, target_sequence in target_sequences.items():
            alignment = aligner.align(source_sequence, target_sequence)[0]
            matches = 0
            source_span = 0
            target_span = 0
            for (source_start, source_end), (target_start, target_end) in zip(
                alignment.aligned[0], alignment.aligned[1]
            ):
                source_span += int(source_end - source_start)
                target_span += int(target_end - target_start)
                matches += sum(
                    source_sequence[i] == target_sequence[j]
                    for i, j in zip(range(source_start, source_end), range(target_start, target_end))
                )
            identity = matches / max(source_span, target_span, 1)
            source_coverage = source_span / max(len(source_sequence), 1)
            target_coverage = target_span / max(len(target_sequence), 1)
            match = ProteinChainMatch(
                source_chain=source_chain,
                target_chain=target_chain,
                identity=float(identity),
                source_coverage=float(source_coverage),
                target_coverage=float(target_coverage),
            )
            score = (match.source_coverage, match.identity, match.target_coverage, matches)
            if best is None or score > best[0]:
                best = (score, match)
    return best[1] if best else None


def find_interface_residues(path: str | Path, cutoff_angstrom: float = 4.5) -> dict[str, int]:
    """Count protein atoms within ``cutoff_angstrom`` of nucleic-acid atoms.

    Counts are a geometric contact-density descriptor, not a binding-energy or
    causal-importance score.
    """

    source = Path(path)
    structure = _structure_parser(source).get_structure(source.stem, str(source))
    model = next(structure.get_models())
    nucleic_atoms = [
        atom
        for residue in model.get_residues()
        if _polymer_type(residue) == "nucleic"
        for atom in residue.get_atoms()
    ]
    if not nucleic_atoms:
        return {}

    nucleic_coords = np.asarray([atom.coord for atom in nucleic_atoms], dtype=float)
    counts: dict[str, int] = {}
    cutoff_sq = float(cutoff_angstrom) ** 2
    # Chunking prevents a large temporary distance tensor for bigger complexes.
    for chain in model:
        chain_id = str(chain.id).strip() or "_"
        for residue in chain:
            if _polymer_type(residue) != "protein":
                continue
            contact_count = 0
            for atom in residue.get_atoms():
                delta = nucleic_coords - np.asarray(atom.coord, dtype=float)
                contact_count += int(np.count_nonzero(np.einsum("ij,ij->i", delta, delta) <= cutoff_sq))
            if contact_count:
                number = int(residue.id[1])
                insertion = str(residue.id[2]).strip()
                counts[f"{chain_id}:{number}{insertion}"] = contact_count
    return counts


def structure_metrics(data: StructureData, highlighted_keys: Iterable[str] = ()) -> dict[str, int]:
    highlighted = set(highlighted_keys)
    available = {r.key for r in data.residues}
    return {
        "chains": len(data.chains),
        "residues": len(data.residues),
        "protein_residues": len(data.protein_residues),
        "nucleic_residues": len(data.nucleic_residues),
        "atoms": data.atom_count,
        "highlighted": len(highlighted & available),
    }


def _trace_coordinates(residues: list[ResiduePoint], max_gap: float) -> tuple[list, list, list, list[str]]:
    xs: list[float | None] = []
    ys: list[float | None] = []
    zs: list[float | None] = []
    labels: list[str | None] = []
    previous: np.ndarray | None = None
    for residue in residues:
        current = np.asarray(residue.coord, dtype=float)
        if previous is not None and float(np.linalg.norm(current - previous)) > max_gap:
            xs.append(None)
            ys.append(None)
            zs.append(None)
            labels.append(None)
        xs.append(float(current[0]))
        ys.append(float(current[1]))
        zs.append(float(current[2]))
        labels.append(f"{residue.key} · {residue.name}")
        previous = current
    return xs, ys, zs, labels


def build_structure_figure(
    data: StructureData,
    highlighted_keys: Iterable[str] = (),
    contact_counts: Mapping[str, int] | None = None,
    representation: str = "骨架",
    show_nucleic: bool = True,
) -> go.Figure:
    """Create an offline, rotatable residue-level molecular viewer."""

    highlighted = set(highlighted_keys)
    contact_counts = dict(contact_counts or {})
    fig = go.Figure()
    protein_chains = tuple(dict.fromkeys(r.chain for r in data.protein_residues))

    for index, chain_id in enumerate(protein_chains):
        residues = [r for r in data.protein_residues if r.chain == chain_id]
        xs, ys, zs, labels = _trace_coordinates(residues, max_gap=7.0)
        colour = CHAIN_COLOURS[index % len(CHAIN_COLOURS)]
        marker_size = 5 if representation == "殘基點雲" else 2.8
        marker_opacity = 0.72 if representation == "殘基點雲" else 0.55
        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines+markers",
                line={"color": colour, "width": 7 if representation == "骨架" else 3},
                marker={"color": colour, "size": marker_size, "opacity": marker_opacity},
                text=labels,
                hovertemplate="%{text}<extra></extra>",
                name=f"蛋白鏈 {chain_id}",
                connectgaps=False,
            )
        )

    if show_nucleic:
        nucleic_chains = tuple(dict.fromkeys(r.chain for r in data.nucleic_residues))
        for chain_id in nucleic_chains:
            residues = [r for r in data.nucleic_residues if r.chain == chain_id]
            xs, ys, zs, labels = _trace_coordinates(residues, max_gap=11.0)
            fig.add_trace(
                go.Scatter3d(
                    x=xs,
                    y=ys,
                    z=zs,
                    mode="lines+markers",
                    line={"color": "#D1495B", "width": 7},
                    marker={"color": "#F4A261", "size": 5.5, "opacity": 0.95},
                    text=labels,
                    hovertemplate="%{text}<extra></extra>",
                    name=f"核酸鏈 {chain_id}",
                    connectgaps=False,
                )
            )

    site_residues = [r for r in data.protein_residues if r.key in highlighted]
    if site_residues:
        site_values = [float(contact_counts.get(r.key, 1)) for r in site_residues]
        site_labels = [
            f"{r.key} · {r.name}<br>幾何接觸計數：{int(contact_counts.get(r.key, 0))}"
            if contact_counts
            else f"{r.key} · {r.name}"
            for r in site_residues
        ]
        fig.add_trace(
            go.Scatter3d(
                x=[r.coord[0] for r in site_residues],
                y=[r.coord[1] for r in site_residues],
                z=[r.coord[2] for r in site_residues],
                mode="markers",
                marker={
                    "size": 9,
                    "color": site_values,
                    "colorscale": [[0, "#F6BD60"], [1, "#C44536"]],
                    "showscale": bool(contact_counts),
                    "colorbar": {"title": "接觸<br>計數", "thickness": 10, "len": 0.42},
                    "line": {"color": "#FFF8E7", "width": 1.5},
                    "opacity": 1,
                },
                text=site_labels,
                hovertemplate="%{text}<extra></extra>",
                name="目標位點",
            )
        )

    ligand_residues = [r for r in data.residues if r.polymer == "other" and r.name not in {"HOH", "WAT"}]
    if ligand_residues:
        fig.add_trace(
            go.Scatter3d(
                x=[r.coord[0] for r in ligand_residues],
                y=[r.coord[1] for r in ligand_residues],
                z=[r.coord[2] for r in ligand_residues],
                mode="markers",
                marker={"size": 4, "color": "#7A5195", "opacity": 0.75},
                text=[f"{r.key} · {r.name}" for r in ligand_residues],
                hovertemplate="%{text}<extra></extra>",
                name="其他分子",
            )
        )

    fig.update_layout(
        height=540,
        margin={"l": 0, "r": 0, "t": 6, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel={"bgcolor": "#102A43", "font": {"color": "white"}},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 0.01,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(255,255,255,.78)",
        },
        scene={
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "zaxis": {"visible": False},
            "aspectmode": "data",
            "bgcolor": "rgba(0,0,0,0)",
            "camera": {"eye": {"x": 1.55, "y": 1.35, "z": 0.95}},
        },
        uirevision=data.source_name,
    )
    return fig


def interface_table(data: StructureData, contacts: Mapping[str, int]):
    """Return display-ready interface rows without introducing a pandas dependency."""

    lookup = {r.key: r for r in data.protein_residues}
    rows = []
    for key, count in sorted(contacts.items(), key=lambda item: item[1], reverse=True):
        residue = lookup.get(key)
        if residue is not None:
            rows.append({"殘基": key, "種類": residue.name, "幾何接觸計數": int(count)})
    return rows
