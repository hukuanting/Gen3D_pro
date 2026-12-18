"""
predictor.py
============
Inference API for the DualTowerModel.

Enforces the strict inference contract: no dna_* geometry tensors are allowed.
Takes purely a protein site graph + a list of candidate aptamer sequences,
and returns compatibility scores.
"""
from __future__ import annotations
import math
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from ..models.dual_tower import DualTowerModel
from ..config.model_config import FinetuneRunConfig, PretrainRunConfig
from ..utils.checkpoint import load_checkpoint, restore_models
from ..data.sequence_utils import encode_dna_sequence, compute_folding_features
from ..data.collators import _build_protein_batch, _pad_tokens, _stack_varlen


class AptamerPredictor:
    """End-to-end predictor for protein site ↔ aptamer compatibility."""

    def __init__(self, checkpoint_path: str | Path, device: str = "cuda"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.ckpt_path = Path(checkpoint_path)
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.ckpt_path}")

        # Load ckpt
        ckpt = load_checkpoint(self.ckpt_path, self.device)
        if not ckpt:
             raise ValueError(f"Failed to load checkpoint at {self.ckpt_path}")
             
        if "generator_state_dict" in ckpt and "protein_tower_state_dict" not in ckpt:
            print(f"[WARNING] You are loading a GENERATOR checkpoint into AptamerPredictor.")
            print(f"          This file ({self.ckpt_path.name}) likely only contains Stage B weights.")
            print(f"          Expected Stage A (DualTower) keys were not found.")

        if "config" not in ckpt:
            raise ValueError("Checkpoint does not contain config payload.")

        # Reconstruct config from the checkpoint payload.
        cfg_dict = ckpt["config"]
        if "training_stage" in cfg_dict or "feature_dir" in cfg_dict:
            self.cfg = FinetuneRunConfig.from_dict(cfg_dict)
        else:
            self.cfg = PretrainRunConfig.from_dict(cfg_dict)

        # Init model
        self.model = DualTowerModel(self.cfg.protein, self.cfg.dna, self.cfg.heads).to(self.device)

        # Restore weights
        summary = restore_models(
            ckpt,
            protein_tower=self.model.protein_tower,
            dna_tower=self.model.dna_tower,
            compat_head=self.model.compat_head,
            kd_head=self.model.kd_head,
            struct_head=self.model.struct_head,
            seq_map_site_proj=self.model.seq_map_site_proj,
            seq_map_key_proj=self.model.seq_map_key_proj,
            strict=True,
        )
        print(f"[Predictor] Loaded checkpoint {self.ckpt_path.name}")
        for mod, stats in summary.items():
            if isinstance(stats, dict):
                print(f"  {mod}: {stats['loaded']} loaded, {stats['missing']} missing.")

        self.model.eval()

    def _prepare_protein(self, site_graph: dict) -> dict:
        """Strip supervision tensors and wrap in batch."""
        clean_graph = {
            "x_lock": site_graph.get("x_lock", site_graph.get("x")).float(),
            "x_esm": site_graph.get("x_esm", torch.zeros((0,0))),
            "pos": site_graph.get("pos").float(),
            "edge_index": site_graph.get("edge_index").long(),
            "edge_attr": site_graph.get("edge_attr").float(),
        }
        if clean_graph["x_esm"].ndim == 1:
            clean_graph["x_esm"] = clean_graph["x_esm"].unsqueeze(-1)
        if clean_graph["x_esm"].size(1) == 0:
            clean_graph["x_esm"] = torch.zeros((clean_graph["x_lock"].size(0), 0), dtype=torch.float32)

        batch = _build_protein_batch([clean_graph])
        return {k: v.to(self.device) for k, v in batch.items()}

    def _prepare_dna(self, sequences: List[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tokenize and pad sequences + folding features."""
        toks = [encode_dna_sequence(s) for s in sequences]
        folds = [compute_folding_features(s) for s in sequences]
        tok_t, len_t = _pad_tokens(toks)
        fold_t = _stack_varlen(folds)
        return tok_t.to(self.device), len_t.to(self.device), fold_t.to(self.device)

    @torch.no_grad()
    def predict(
        self,
        site_graph: dict,
        sequences: List[str],
        batch_size: int = 128,
        lock_scale: float = 1.0,
        esm_scale: float = 1.0,
    ) -> List[Dict[str, float]]:
        """
        Rank candidate aptamer sequences against a pure protein site graph.

        Args:
            site_graph: Raw .pt dictionary containing ONLY x_lock, x_esm, pos, edge_index, edge_attr.
            sequences: List of ACGT sequence strings.
            batch_size: Max DNA sequences to process at once.

        Returns:
            List of dictionaries [{seq, compat_score, kd_pred}, ...]
        """
        p_batch = self._prepare_protein(site_graph)
        site_emb = self.model.encode_protein(p_batch, lock_scale, esm_scale)
        # site_emb is [1, site_dim]

        results = []
        for i in range(0, len(sequences), batch_size):
            chunk = sequences[i:i + batch_size]
            tok_t, len_t, fold_t = self._prepare_dna(chunk)

            dna_emb, _ = self.model.encode_dna(tok_t, len_t, fold_t, return_attn=False)
            # dna_emb is [len(chunk), dna_dim]

            s_exp = site_emb.expand(len(chunk), -1)
            preds = self.model.predict(s_exp, dna_emb, return_dict=True)

            compat = preds["compat_logits"].cpu().tolist()
            kd = preds["kd_pred"].cpu().tolist()

            for seq, c, k in zip(chunk, compat, kd):
                results.append({
                    "sequence": seq,
                    "compatibility_score": c,
                    "kd_proxy": k,
                })

        return results
