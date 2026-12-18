"""
sequence_losses.py
==================
Sequence mapping InfoNCE and NT-level attention supervision.
"""
from __future__ import annotations
import math

import torch
import torch.nn.functional as F

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..training.memory_bank import MemoryBank


def seq_map_contrastive_loss(
    site_proj: torch.Tensor,
    dna_proj: torch.Tensor,
    temperature: float | torch.Tensor = 0.07,
    memory_bank: MemoryBank | None = None,
    target_site_proj: torch.Tensor | None = None,
    target_dna_proj: torch.Tensor | None = None,
    positive_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric InfoNCE loss between site and DNA projections.

    Args:
        site_proj: [B, D] L2-normalized site sequence projection
        dna_proj:  [B, D] L2-normalized DNA sequence projection
        temperature: Softmax temperature

    Returns:
        loss_scalar
    """
    bsz = site_proj.size(0)
    if bsz <= 1:
        return torch.zeros((), device=site_proj.device)

    if torch.is_tensor(temperature):
        t = temperature.to(device=site_proj.device, dtype=site_proj.dtype).clamp(min=1e-4)
    else:
        t = torch.tensor(max(1e-4, float(temperature)), device=site_proj.device, dtype=site_proj.dtype)
    target_site = target_site_proj if target_site_proj is not None else site_proj
    target_dna = target_dna_proj if target_dna_proj is not None else dna_proj
    sim = torch.matmul(site_proj, target_dna.t()) / t

    if memory_bank is not None:
        mb_keys = memory_bank.get()  # [M, D]
        if mb_keys.size(0) > 0:
            sim_mb = torch.matmul(site_proj, mb_keys.t()) / t
            sim = torch.cat([sim, sim_mb], dim=-1)

    if positive_mask is not None:
        if memory_bank is not None and sim.size(1) > bsz:
            # Pad mask for memory bank (all zeros since MB items are negative)
            pad_mask = torch.zeros((bsz, sim.size(1) - bsz), device=site_proj.device)
            target = torch.cat([positive_mask, pad_mask], dim=1)
        else:
            target = positive_mask
            
        target_norm = target / target.sum(dim=1, keepdim=True).clamp(min=1e-6)
        loss_site_to_dna = F.cross_entropy(sim, target_norm)
        # Note: dna_to_site doesn't support memory bank conceptually here
        loss_dna_to_site = F.cross_entropy(torch.matmul(dna_proj, target_site.t()) / t, positive_mask / positive_mask.sum(dim=1, keepdim=True).clamp(min=1e-6))
    else:
        labels = torch.arange(bsz, dtype=torch.long, device=site_proj.device)
        loss_site_to_dna = F.cross_entropy(sim, labels)
        loss_dna_to_site = F.cross_entropy(torch.matmul(dna_proj, target_site.t()) / t, labels)
        
    loss = 0.5 * (loss_site_to_dna + loss_dna_to_site)

    if memory_bank is not None:
        memory_bank.push(target_dna)

    return loss


def nt_attention_supervision_loss(
    attn_weights: torch.Tensor,
    target_scores: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """KL Divergence to guide Transformer attention towards target NTs.

    Args:
        attn_weights: [B, L] predicted attention weights (sum to 1 over valid positions)
        target_scores: [B, L] target contact/proximity scores
        valid_mask: [B, L] boolean/float mask where 1.0 is valid

    Returns:
        loss_scalar
    """
    if attn_weights is None or attn_weights.numel() == 0:
        return torch.zeros((), device=target_scores.device if target_scores is not None else "cpu")

    # Normalize target scores to form a valid probability distribution
    target = target_scores * valid_mask
    denom = target.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    target_dist = target / denom

    # Prevent log(0) in KL
    pred_dist = (attn_weights * valid_mask).clamp(min=1e-8)
    tgt = target_dist.clamp(min=1e-8)

    # KL(target || pred) = sum(target * log(target / pred))
    kl = (target_dist * (torch.log(tgt) - torch.log(pred_dist))).sum(dim=-1)

    # Average over batch where target had valid positives
    has_target = (target.sum(dim=-1) > 0).float()
    if has_target.sum() < 1e-6:
        return torch.zeros_like(kl.sum())

    return (kl * has_target).sum() / has_target.sum()
