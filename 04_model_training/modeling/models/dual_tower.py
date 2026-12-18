"""
dual_tower.py
=============
Combines ProteinTower, DNATower, and all supervision heads into the final
DualTowerModel. This represents Stage A (matching).

By design, the model never sees `dna_*` geometry tensors. It strictly accepts
protein geometry + dna sequence.
"""
from __future__ import annotations
from typing import Dict, Optional, Tuple, Any

import torch
import torch.nn as nn

from ..config.model_config import ProteinTowerConfig, DNATowerConfig, HeadConfig
from .protein_tower import ProteinTower
from .dna_tower import TransformerDNAEncoder
from .heads import CompatibilityHead, KDRegressionHead, StructProxyHead, SeqMapProjection


class DualTowerModel(nn.Module):
    """
    Dual-tower Apta3D model for protein site ↔ aptamer matching.
    """

    def __init__(
        self,
        protein_cfg: ProteinTowerConfig,
        dna_cfg: DNATowerConfig,
        head_cfg: HeadConfig,
    ):
        super().__init__()
        self.protein_tower = ProteinTower(protein_cfg)
        self.dna_tower = TransformerDNAEncoder(dna_cfg)

        site_dim = self.protein_tower.out_dim
        dna_dim = self.dna_tower.out_dim
        joint_dim = site_dim + dna_dim

        self.compat_head = CompatibilityHead(joint_dim, head_cfg)
        self.kd_head = KDRegressionHead(joint_dim, head_cfg)
        self.struct_head = StructProxyHead(site_dim, head_cfg)

        self.seq_map_site_proj = SeqMapProjection(site_dim, head_cfg.seq_map_dim)
        self.seq_map_key_proj = SeqMapProjection(dna_dim, head_cfg.seq_map_dim)

    def encode_protein(self, batch: dict, lock_scale: float = 1.0, esm_scale: float = 1.0) -> torch.Tensor:
        """Encode batched protein graphs. Returns [B, site_dim]."""
        return self.protein_tower(batch, lock_scale=lock_scale, esm_scale=esm_scale)

    def encode_dna(
        self,
        tokens: torch.Tensor,
        lengths: torch.Tensor,
        fold: Optional[torch.Tensor] = None,
        return_attn: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Encode DNA sequences. Returns (dna_emb, nt_attn)."""
        emb, attn, _ = self.dna_tower.encode(tokens, lengths, fold, return_attn=return_attn)
        return emb, attn

    def predict(
        self,
        site_emb: torch.Tensor,
        dna_emb: torch.Tensor,
        return_dict: bool = False
    ) -> torch.Tensor | Dict[str, torch.Tensor]:
        """
        Pure inference method.

        Args:
            site_emb: [B, site_dim]
            dna_emb: [B, dna_dim] (or broadcastable, e.g., cross-product ranking)

        Returns:
            compat_logits [B] OR dict with all inference-time predictions.
        """
        joint_emb = torch.cat([site_emb, dna_emb], dim=-1)
        compat_logits = self.compat_head(joint_emb)
        if not return_dict:
            return compat_logits

        kd_pred = self.kd_head(joint_emb)
        return {
            "compat_logits": compat_logits,
            "kd_pred": kd_pred,
        }

    def forward(
        self,
        graph_batch: dict,
        dna_tokens: torch.Tensor,
        dna_lengths: torch.Tensor,
        dna_fold: Optional[torch.Tensor] = None,
        return_attn: bool = True,
        lock_scale: float = 1.0,
        esm_scale: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Full forward pass generating outputs for all multi-task heads.
        Used strictly during training/evaluation.

        Raises:
            KeyError: if dna_contact_mask or similar supervision tensors exist
                      in graph_batch but are consumed by the code. We explicitly
                      do NOT consume them here. They belong in the loss.
        """
        site_emb = self.encode_protein(graph_batch, lock_scale, esm_scale)
        dna_emb, nt_attn = self.encode_dna(dna_tokens, dna_lengths, dna_fold, return_attn=return_attn)

        joint_emb = torch.cat([site_emb, dna_emb], dim=-1)

        compat_logits = self.compat_head(joint_emb)
        kd_pred = self.kd_head(joint_emb)
        struct_pred = self.struct_head(site_emb)

        site_proj = self.seq_map_site_proj(site_emb)
        dna_proj = self.seq_map_key_proj(dna_emb)

        return {
            "compat_logits": compat_logits,
            "kd_pred": kd_pred,
            "struct_pred": struct_pred,
            "site_emb": site_emb,
            "dna_emb": dna_emb,
            "site_seq_proj": site_proj,
            "dna_seq_proj": dna_proj,
            "nt_attn": nt_attn,
        }
