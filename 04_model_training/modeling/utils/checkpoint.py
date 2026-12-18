"""
checkpoint.py — Checkpoint save / load / partial-load utilities.

All checkpoints store the full model state dict under well-known keys so
that pretrain → finetune transfer and resume are fully automatic.
"""
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


# Keys used in every checkpoint produced by this system.
_KNOWN_KEYS = [
    "protein_tower_state_dict",
    "dna_tower_state_dict",
    "compat_head_state_dict",
    "kd_head_state_dict",
    "struct_head_state_dict",
    "seq_map_site_proj_state_dict",
    "seq_map_key_proj_state_dict",
    "optimizer_state_dict",
    "scheduler_state_dict",
    "epoch",
    "best_val",
    "best_val_ref",
    "best_pair_acc",
    "bad_epochs",
    "config",
    "val_metrics",
]


def save_checkpoint(path: Path | str, payload: Dict[str, Any]) -> None:
    """Atomically save a checkpoint dict."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(
    path: Path | str,
    device: torch.device | str = "cpu",
) -> Dict[str, Any]:
    """Load a checkpoint; returns empty dict if not found."""
    path = Path(path)
    if not path.exists():
        return {}
    return torch.load(path, map_location=device, weights_only=False)


def load_partial(
    module: nn.Module,
    state_dict: Dict[str, Any],
    strict: bool = False,
) -> tuple[list[str], list[str]]:
    """Load compatible weights from state_dict into module, skipping shape mismatches.

    Returns:
        (missing_keys, skipped_keys)  — for logging purposes.
    """
    own = module.state_dict()
    compatible: Dict[str, Any] = {}
    skipped: list[str] = []
    for k, v in state_dict.items():
        if k in own and tuple(getattr(v, "shape", ())) == tuple(own[k].shape):
            compatible[k] = v
        else:
            skipped.append(k)
    missing, unexpected = module.load_state_dict(compatible, strict=strict)
    return list(missing), skipped


def build_checkpoint(
    *,
    epoch: int,
    protein_tower: nn.Module,
    dna_tower: nn.Module,
    compat_head: nn.Module,
    kd_head: nn.Module,
    struct_head: nn.Module,
    seq_map_site_proj: nn.Module,
    seq_map_key_proj: nn.Module,
    optimizer: Optional[Any] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    best_val: float = float("inf"),
    best_val_ref: float = float("inf"),
    best_pair_acc: float = 0.0,
    bad_epochs: int = 0,
    config: Optional[dict] = None,
    val_metrics: Optional[dict] = None,
    rng_state: Optional[dict] = None,
) -> Dict[str, Any]:
    """Build a complete checkpoint dict from current model states."""
    ckpt: Dict[str, Any] = {
        "epoch": epoch,
        "protein_tower_state_dict": protein_tower.state_dict(),
        "dna_tower_state_dict": dna_tower.state_dict(),
        "compat_head_state_dict": compat_head.state_dict(),
        "kd_head_state_dict": kd_head.state_dict(),
        "struct_head_state_dict": struct_head.state_dict(),
        "seq_map_site_proj_state_dict": seq_map_site_proj.state_dict(),
        "seq_map_key_proj_state_dict": seq_map_key_proj.state_dict(),
        "best_val": best_val,
        "best_val_ref": best_val_ref,
        "best_pair_acc": best_pair_acc,
        "bad_epochs": bad_epochs,
        "config": config or {},
        "val_metrics": val_metrics or {},
    }
    if optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        ckpt["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        ckpt["scaler_state_dict"] = scaler.state_dict()
    if rng_state is not None:
        ckpt["rng_state"] = rng_state
    return ckpt


def restore_models(
    ckpt: Dict[str, Any],
    *,
    protein_tower: nn.Module,
    dna_tower: nn.Module,
    compat_head: nn.Module,
    kd_head: nn.Module,
    struct_head: nn.Module,
    seq_map_site_proj: nn.Module,
    seq_map_key_proj: nn.Module,
    optimizer: Optional[Any] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    strict: bool = False,
) -> dict:
    """Restore model states from a checkpoint dict. Returns a summary dict with
    loaded/missing/skipped counts per module for logging."""
    summary: dict = {}
    _pairs = [
        ("protein_tower", protein_tower, "protein_tower_state_dict"),
        ("dna_tower", dna_tower, "dna_tower_state_dict"),
        ("compat_head", compat_head, "compat_head_state_dict"),
        ("kd_head", kd_head, "kd_head_state_dict"),
        ("struct_head", struct_head, "struct_head_state_dict"),
        ("seq_map_site_proj", seq_map_site_proj, "seq_map_site_proj_state_dict"),
        ("seq_map_key_proj", seq_map_key_proj, "seq_map_key_proj_state_dict"),
    ]
    for name, mod, key in _pairs:
        if key in ckpt:
            missing, skipped = load_partial(mod, ckpt[key], strict=strict)
            n_loaded = len(ckpt[key]) - len(skipped)
            summary[name] = {"loaded": n_loaded, "missing": len(missing), "skipped": len(skipped)}
        else:
            summary[name] = {"loaded": 0, "missing": "NOT FOUND", "skipped": 0}
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            summary["optimizer"] = "restored"
        except Exception as e:
            summary["optimizer"] = f"failed: {e}"
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        try:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            summary["scheduler"] = "restored"
        except Exception as e:
            summary["scheduler"] = f"failed: {e}"
    if scaler is not None and "scaler_state_dict" in ckpt:
        try:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
            summary["scaler"] = "restored"
        except Exception as e:
            summary["scaler"] = f"failed: {e}"
    return summary
