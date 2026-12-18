from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd
import torch

from scripts.modeling.config.model_config import FinetuneRunConfig, PretrainRunConfig
from scripts.modeling.models.dual_tower import DualTowerModel
from scripts.modeling.utils.checkpoint import load_checkpoint, restore_models


XLOCK_FEATURE_NAMES = [
    "AA_ALA", "AA_ARG", "AA_ASN", "AA_ASP", "AA_CYS",
    "AA_GLN", "AA_GLU", "AA_GLY", "AA_HIS", "AA_ILE",
    "AA_LEU", "AA_LYS", "AA_MET", "AA_PHE", "AA_PRO",
    "AA_SER", "AA_THR", "AA_TRP", "AA_TYR", "AA_VAL",
    "Charge", "Hydrophobicity", "H-bond Donor", "H-bond Acceptor",
    "Aromaticity", "SASA (norm)", "Surface Exposure",
    "B-factor (norm)", "Pocketness", "Planarity", "Linearity",
    "Curvature", "Density",
]

AA_NAMES = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
]

XAI_DEFAULT_METADATA_CANDIDATES = [
    # Spec 路徑：保留優先序，但目前 workspace 可能不存在。
    Path("03_training_data/finetune/metadata.parquet"),
    Path("01_raw_data/finetune/finetune_master_metadata.parquet"),
    # 目前專案實際可用的 per-site graph metadata。
    Path("03_training_data/finetune/metadata.parquet"),
    Path("01_raw_data/finetune/finetune_master_metadata.parquet"),
    Path("03_training_data/pretrain/metadata.parquet"),
]


def resolve_dataset_path(dataset_path: str | Path) -> Path:
    requested = Path(dataset_path)
    if (requested / "metadata.parquet").exists():
        return requested
    fallbacks = [
        Path("03_training_data/finetune"),
        Path("03_training_data/finetune"),
    ]
    for path in fallbacks:
        if (path / "metadata.parquet").exists():
            print(f"[xai] dataset_path {requested} not found; using {path}")
            return path
    raise FileNotFoundError(f"No metadata.parquet found at {requested} or known fallback paths.")


def resolve_metadata_file(metadata_path: str | Path | None = None) -> tuple[Path, Path]:
    """Resolve an XAI metadata parquet and its dataset root.

    與 spec 的差異：目前專案實際有 graph_path 的資料在
    `03_training_data/finetune/metadata.parquet`，
    因此未指定時會自動 fallback 到該 per-site metadata。
    """
    candidates: list[Path]
    if metadata_path is None or str(metadata_path).strip() == "":
        candidates = XAI_DEFAULT_METADATA_CANDIDATES
    else:
        requested = Path(metadata_path)
        candidates = [requested / "metadata.parquet"] if requested.is_dir() else [requested]
        candidates.extend(p for p in XAI_DEFAULT_METADATA_CANDIDATES if p not in candidates)

    for candidate in candidates:
        if candidate.exists() and candidate.suffix.lower() == ".parquet":
            return candidate, candidate.parent
    shown = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"No XAI metadata parquet found. Tried: {shown}")


def _resolve_graph_path(path_value: str, dataset_root: Path) -> Path:
    raw = Path(str(path_value))
    if raw.exists():
        return raw
    candidate = dataset_root / "graphs" / raw.name
    if candidate.exists():
        return candidate
    candidate = Path("03_training_data/finetune/graphs") / raw.name
    if candidate.exists():
        return candidate
    candidate = Path("03_training_data/finetune/graphs") / raw.name
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Graph file not found for metadata graph_path={path_value!r}")


def _blind_hotspot_like(path_value: str) -> bool:
    """Return True for graph names with BH/blind-hotspot suffixes.

    Spec 要求避免 graph 檔名後綴含 BH，例如 `1A0A_all_c_BH1.pt`。
    """
    stem = Path(str(path_value)).stem.upper()
    return bool(re.search(r"(^|[_-])BH\d*$", stem) or "_BH" in stem)


def load_xai_sample_rows(
    metadata_path: str | Path | None = None,
    n_samples: int = 300,
    seed: int = 42,
    sequence_col: str | None = None,
    exclude_blind_hotspots: bool = True,
) -> pd.DataFrame:
    """Load sample rows for the task-spec XAI experiments.

    Output:
        DataFrame with at least `sample_id`, `graph_path`, `aptamer_sequence_model`.

    關鍵資料流：
    metadata parquet -> 修復 stale graph_path -> 排除 BH/blind-hotspot ->
    固定 seed sampling。這裡不載入 graph tensor，讓 pipeline 可逐筆 stream。
    """
    metadata_file, dataset_root = resolve_metadata_file(metadata_path)
    df = pd.read_parquet(metadata_file).copy()

    seq_candidates = [sequence_col] if sequence_col else []
    seq_candidates.extend(["aptamer_sequence_model", "dna_sequence", "sequence"])
    seq_col = next((c for c in seq_candidates if c and c in df.columns), None)
    if seq_col is None:
        raise RuntimeError(f"{metadata_file} has no usable DNA sequence column.")

    if "aptamer_sequence_model" not in df.columns:
        df["aptamer_sequence_model"] = df[seq_col]
    else:
        df["aptamer_sequence_model"] = df["aptamer_sequence_model"].fillna(df[seq_col])

    if "sample_id" not in df.columns:
        if "record_id" in df.columns:
            df["sample_id"] = df["record_id"].astype(str)
        else:
            df["sample_id"] = [f"sample_{i}" for i in range(len(df))]

    if "graph_path" not in df.columns:
        if "sample_id" not in df.columns:
            raise RuntimeError(f"{metadata_file} is missing graph_path and sample_id.")
        graph_root = dataset_root / "graphs"
        df["graph_path"] = df["sample_id"].astype(str).map(lambda s: str(graph_root / f"{s}.pt"))

    df = df[df["aptamer_sequence_model"].notna()].copy()
    df["aptamer_sequence_model"] = df["aptamer_sequence_model"].astype(str).str.strip()
    df = df[df["aptamer_sequence_model"].ne("") & df["aptamer_sequence_model"].str.lower().ne("nan")].copy()
    df = df[df["graph_path"].astype(str).str.strip().ne("")].copy()

    if exclude_blind_hotspots:
        if "is_blind_hotspot" in df.columns:
            keep = pd.to_numeric(df["is_blind_hotspot"], errors="coerce").fillna(0).astype(int).eq(0)
            df = df[keep].copy()
        df = df[~df["graph_path"].astype(str).map(_blind_hotspot_like)].copy()

    kept_rows = []
    for _, row in df.iterrows():
        try:
            graph_path = _resolve_graph_path(str(row["graph_path"]), dataset_root)
        except FileNotFoundError:
            continue
        kept = row.copy()
        kept["graph_path"] = str(graph_path)
        kept_rows.append(kept)

    if not kept_rows:
        raise RuntimeError(f"No valid graph rows found for XAI metadata {metadata_file}.")

    out = pd.DataFrame(kept_rows).reset_index(drop=True)
    if n_samples > 0 and len(out) > int(n_samples):
        out = out.sample(n=int(n_samples), random_state=int(seed)).reset_index(drop=True)
    return out


def load_all_graph_rows(dataset_path: str | Path) -> tuple[pd.DataFrame, list[dict]]:
    dataset_root = resolve_dataset_path(dataset_path)
    metadata_path = dataset_root / "metadata.parquet"
    df = pd.read_parquet(metadata_path).copy()
    if "graph_path" not in df.columns:
        raise RuntimeError(f"{metadata_path} is missing required graph_path column.")
    df = df[df["graph_path"].astype(str).ne("")].reset_index(drop=True)
    graphs: list[dict] = []
    kept_rows = []
    for _, row in df.iterrows():
        try:
            graph_path = _resolve_graph_path(str(row["graph_path"]), dataset_root)
        except FileNotFoundError:
            continue
        graph = torch.load(str(graph_path), map_location="cpu", weights_only=False)
        graphs.append(graph)
        kept = row.copy()
        kept["graph_path"] = str(graph_path)
        kept_rows.append(kept)
    if not graphs:
        raise RuntimeError(f"No loadable graph_path entries found in {metadata_path}.")
    return pd.DataFrame(kept_rows).reset_index(drop=True), graphs


def load_all_graphs(dataset_path: str | Path) -> list[dict]:
    _, graphs = load_all_graph_rows(dataset_path)
    return graphs


def load_dual_tower(checkpoint: str | Path, device: torch.device) -> DualTowerModel:
    ckpt = load_checkpoint(checkpoint, device)
    if not ckpt:
        raise FileNotFoundError(f"Unable to load scorer checkpoint: {checkpoint}")
    cfg_dict = ckpt.get("config", {})
    cfg = FinetuneRunConfig.from_dict(cfg_dict) if ("training_stage" in cfg_dict or "feature_dir" in cfg_dict) else PretrainRunConfig.from_dict(cfg_dict)
    model = DualTowerModel(cfg.protein, cfg.dna, cfg.heads).to(device)
    restore_models(
        ckpt,
        protein_tower=model.protein_tower,
        dna_tower=model.dna_tower,
        compat_head=model.compat_head,
        kd_head=model.kd_head,
        struct_head=model.struct_head,
        seq_map_site_proj=model.seq_map_site_proj,
        seq_map_key_proj=model.seq_map_key_proj,
        strict=True,
    )
    model.eval()
    return model


def graph_to_protein_dict(graph: dict) -> dict:
    x_lock = graph.get("x_lock", graph.get("x")).float()
    x_esm = graph.get("x_esm", torch.zeros((x_lock.size(0), 0), dtype=torch.float32)).float()
    if x_esm.ndim == 1:
        x_esm = x_esm.unsqueeze(-1)
    return {
        "x_lock": x_lock,
        "x_esm": x_esm,
        "pos": graph.get("pos", torch.zeros((x_lock.size(0), 3), dtype=torch.float32)).float(),
        "edge_index": graph.get("edge_index", torch.zeros((2, 0), dtype=torch.long)).long(),
        "edge_attr": graph.get("edge_attr", torch.zeros((graph.get("edge_index", torch.zeros((2, 0))).shape[1], 45), dtype=torch.float32)).float(),
    }
