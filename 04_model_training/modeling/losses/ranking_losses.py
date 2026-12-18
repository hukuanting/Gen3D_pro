"""
ranking_losses.py
=================
Implementation of contrastive margin ranking and in-batch site-dna matching losses.
"""
from __future__ import annotations
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def margin_ranking_loss(
    pos_logits: torch.Tensor,
    neg_logits: torch.Tensor,
    neg_bind_score: torch.Tensor,
    margin_start: float = 0.08,
    margin_end: float = 0.25,
    warm_epochs: int = 25,
    current_epoch: int = 1,
    adapt_hardness: float = 0.5,
    floor_ratio: float = 0.35,
    loss_type: str = "softplus",
    sample_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute hardness-aware margin ranking loss.

    Returns:
        (loss_mean, rank_acc)
    """
    progress = min(1.0, max(0.0, current_epoch / float(max(1, warm_epochs))))
    margin_base = margin_start + (margin_end - margin_start) * (0.5 * (1.0 - math.cos(math.pi * progress)))

    # Hardness adaptation
    neg_is_hard = neg_bind_score > 0.6
    neg_is_med = (neg_bind_score > 0.4) & (neg_bind_score <= 0.6)
    hardness = torch.ones_like(neg_bind_score)
    hardness = torch.where(neg_is_hard, hardness * 1.0, hardness)
    hardness = torch.where(neg_is_med, hardness * 0.7, hardness)
    hardness = torch.where(~neg_is_hard & ~neg_is_med, hardness * 0.3, hardness)

    ad_margin = margin_base * (1.0 - adapt_hardness * hardness)
    floor = margin_base * floor_ratio
    margin = torch.clamp(ad_margin, min=floor)

    diff = pos_logits - neg_logits
    if loss_type == "hinge":
        raw_loss = torch.relu(margin - diff)
    else:  # softplus
        raw_loss = F.softplus(margin - diff)

    loss_weight = 1.0 + neg_bind_score
    if sample_weight is not None:
        loss_weight = loss_weight * sample_weight.to(loss_weight.device, dtype=loss_weight.dtype)
    loss = (raw_loss * loss_weight).mean()
    acc = (diff > 0).float().mean()
    return loss, acc


def in_batch_contrastive_loss(
    site_emb: torch.Tensor,
    dna_emb: torch.Tensor,
    head: nn.Module,
    temperature: float = 1.0,
    positive_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-batch compatibility matching. Cross-entropy over the BxB score matrix.

    Args:
        site_emb: [B, site_dim]
        dna_emb: [B, dna_dim]
        head: CompatibilityHead instance taking joint_emb -> scalar
    """
    bsz = site_emb.size(0)
    if bsz <= 1:
        return torch.zeros((), device=site_emb.device)

    # Broadcast to BxBxsite_dim and BxBxdna_dim
    s_exp = site_emb.unsqueeze(1).expand(bsz, bsz, -1)
    d_exp = dna_emb.unsqueeze(0).expand(bsz, bsz, -1)
    joint = torch.cat([s_exp, d_exp], dim=-1)

    logits = head(joint.reshape(bsz * bsz, -1)).reshape(bsz, bsz)
    logits = logits / max(1e-6, temperature)

    if positive_mask is not None:
        target = positive_mask / positive_mask.sum(dim=1, keepdim=True).clamp(min=1e-6)
    else:
        target = torch.arange(bsz, dtype=torch.long, device=site_emb.device)
        
    loss = F.cross_entropy(logits, target)
    return loss
