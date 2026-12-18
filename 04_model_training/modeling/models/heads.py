"""
heads.py
========
Multi-task supervision heads.

All heads branch off from the pooled representations.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..config.model_config import HeadConfig


class CompatibilityHead(nn.Module):
    """Predicts a scalar logit representing compatibility between site and aptamer.

    Input: Concat(site_emb, dna_emb)
    Output: logits (raw scalar, not sigmoid-activated)
    """
    def __init__(self, in_dim: int, cfg: HeadConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, cfg.compat_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.compat_dropout),
            nn.Linear(cfg.compat_hidden_dim, 1)
        )

    def forward(self, joint_emb: torch.Tensor) -> torch.Tensor:
        return self.net(joint_emb).squeeze(-1)


class KDRegressionHead(nn.Module):
    """Predicts standardized KD given a joint embedding.

    Input: Concat(site_emb, dna_emb)
    Output: Predicted (log1p(KD) - mean) / std
    """
    def __init__(self, in_dim: int, cfg: HeadConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, cfg.kd_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.kd_dropout),
            nn.Linear(cfg.kd_hidden_dim, 1)
        )

    def forward(self, joint_emb: torch.Tensor) -> torch.Tensor:
        return self.net(joint_emb).squeeze(-1)


class StructProxyHead(nn.Module):
    """Predicts structure proxy vector given ONLY the protein site embedding.

    This ensures the protein tower independently captures structural geometry.
    Input: site_emb
    Output: 6D structure proxy predictions
    """
    def __init__(self, in_dim: int, cfg: HeadConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, cfg.struct_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.struct_dropout),
            nn.Linear(cfg.struct_hidden_dim, cfg.struct_out_dim)
        )

    def forward(self, site_emb: torch.Tensor) -> torch.Tensor:
        return self.net(site_emb)


class SeqMapProjection(nn.Module):
    """Projects representations to a shared space for InfoNCE contrastive learning.

    We use this twice: once for site_emb, once for dna_emb.
    """
    def __init__(self, in_dim: int, proj_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, proj_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.net(x)
        # L2 normalization is standard for contrastive space
        return torch.nn.functional.normalize(v, p=2, dim=-1)
