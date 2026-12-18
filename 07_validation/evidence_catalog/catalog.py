"""Aggregate-only catalog. A co-record, a reported interaction and an assay are distinct."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
TEXAS = "01_raw_data/finetune/raw/utexas_aptamers.csv"
APTAMERS = "01_raw_data/finetune/raw/aptadb_aptamer.csv"
INTERACTIONS = "01_raw_data/finetune/raw/aptadb_interaction.csv"
STRUCTURES = "01_raw_data/rcsb/pdb_complexes/download_metadata.csv"
EXTERNAL = "07_validation/evidence_catalog/published_counts.json"


def read_fields(path, fields, encoding):
    with path.open(encoding=encoding, newline="") as stream:
        reader = csv.DictReader(stream)
        if any(reader.fieldnames.count(f) != 1 for f in fields):
            raise ValueError(f"Missing or ambiguous columns in {path.name}")
        for row in reader:
            yield tuple((row[k] or "").strip() for k in fields)


def chemistry(label):
    # Keep nonstandard and modified source categories visible.
    if label in {"ssDNA", "dsDNA", "DNA", "RNA", "ssRNA", "dsRNA"}:
        return label[-3:], "as_labelled"
    if label.endswith("-DNA") or label.endswith("-RNA"):
        return label[-3:], "modified"
    if label == "FANA XNA":
        return "XNA", "as_labelled"
    return "unresolved", "unresolved"


def index_materials(aptamer_rows):
    lookup = {}
    for key, label in aptamer_rows:
        if not key or key in lookup:
            raise ValueError("AptaDB molecule key empty or not unique")
        lookup[key] = chemistry(label)[0]
    return lookup


def interaction_totals(lookup, interaction_rows):
    cells, linked = Counter(), set()
    for key, target in interaction_rows:
        if key not in lookup:
            raise ValueError("Interaction has no corresponding molecular record")
        linked.add(key)
        target = target.casefold()
        if target not in {"cell", "molecule", "other", "protein"}:
            target = "unresolved"
        cells[lookup[key], target] += 1
    return cells, len(linked)


def composition_counts(rows):
    totals, keys = Counter(), set()
    title_mentions = 0
    pattern = re.compile(r"\b(?:nanobod(?:y|ies)|vhh|single[- ]domain antibod(?:y|ies))\b", re.I)
    for entry, title, protein, dna, rna in rows:
        key = entry.upper()
        if not key or key in keys:
            raise ValueError("Missing or duplicate structure key")
        keys.add(key)
        counts = tuple(map(int, (protein, dna, rna)))
        if min(counts) < 0:
            raise ValueError("Negative molecule counts")
        totals[tuple(min(2, c) if i == 0 else int(c > 0) for i, c in enumerate(counts))] += 1
        title_mentions += bool(pattern.search(title))
    return totals, keys, title_mentions


def validate_group(item):
    role = item["role"]
    material = item["material"]
    if role == "nanobody" and material != "protein":
        raise ValueError("Nanobody annotation incompatible with polymer type")
    if role == "nucleotide_aptamer" and material not in {"DNA", "RNA", "XNA", "unresolved"}:
        raise ValueError("Invalid nucleotide aptamer material")
    if item["evidence"] == "composition" and role != "unassigned":
        raise ValueError("Composition alone does not assign molecular roles")
    if item["evidence"] == "reported_interaction" and item["unit"] != "interaction_record":
        raise ValueError("Interaction records and molecule counts are separate units")
    if item["location"] == "publication_only" and not item.get("citation"):
        raise ValueError("Missing aggregate citation")
    if type(item["count"]) is not int or item["count"] < 0:
        raise ValueError("Count must be a nonnegative integer")


def catalog(root=ROOT):
    groups = []

    def add(source, unit, evidence, material, role, partner, count, **kwargs):
        record = dict(location="local", source=source, unit=unit, evidence=evidence,
                      material=material, role=role, partner=partner, count=count, **kwargs)
        validate_group(record)
        groups.append(record)

    texas = Counter(chemistry(t) for t, in read_fields(root / TEXAS, ["Type of Nucleic Acid"], "utf-8-sig"))
    for (material, variant), n in sorted(texas.items()):
        add("UTexas", "database_row", "material_annotation", material, "nucleotide_aptamer",
            "unclassified", n, variant=variant)

    molecules = index_materials(read_fields(root / APTAMERS, ["Apta_index", "Aptamer Chemistry"], "cp1252"))
    for material, n in sorted(Counter(molecules.values()).items()):
        add("AptaDB", "molecule_record", "material_annotation", material,
            "nucleotide_aptamer", "unclassified", n)
    cells, linked = interaction_totals(molecules, read_fields(
        root / INTERACTIONS, ["Apta_index", "Target chemistry"], "cp1252"))
    for (material, partner), n in sorted(cells.items()):
        add("AptaDB", "interaction_record", "reported_interaction", material,
            "nucleotide_aptamer", partner, n)

    fields = ["pdb_id", "title", "protein_count", "dna_count", "rna_count"]
    counts, keys, mentions = composition_counts(read_fields(root / STRUCTURES, fields, "utf-8-sig"))
    local_files = {p.stem.upper() for p in (root / STRUCTURES).parent.glob("*.cif") if p.is_file()}
    for (protein, dna, rna), n in sorted(counts.items()):
        add("local_structure_index", "index_row", "composition", "unclassified", "unassigned",
            "unclassified", n, protein_count_band=["0", "1", "2+"][protein],
            dna_present=bool(dna), rna_present=bool(rna))

    for record in json.loads((root / EXTERNAL).read_text(encoding="utf-8")):
        validate_group(record)
        if record["location"] != "publication_only":
            raise ValueError("Published counts cannot contribute to local coverage")
        groups.append(record)
    return {
        "schema_version": 1, "groups": groups,
        "checks": {
            "aptadb_molecules_without_linked_interaction": len(molecules) - linked,
            "aptadb_distinct_molecules_with_linked_interaction": linked,
            "structure_files_not_indexed_by_stem": len(local_files - keys),
            "structure_rows_without_matching_filename": len(keys - local_files),
            "title_mentions_not_validated_nanobody_labels": mentions,
        },
        "sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest()
                   for p in [TEXAS, APTAMERS, INTERACTIONS, STRUCTURES, EXTERNAL]},
        "interpretation": "Non-additive counts. No claim of site-specific binding or of training availability.",
    }


if __name__ == "__main__":
    print(json.dumps(catalog(), indent=2, sort_keys=True))
