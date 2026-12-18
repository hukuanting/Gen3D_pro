"""
regression_losses.py
====================
Continuous regression losses for KD and Structure Proxy prediction.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _masked_mean(loss_vec: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    m = mask.float()
    if weight is not None:
        m = m * weight.float()
    denom = m.sum()
    if float(denom.item()) <= 1e-8:
        return loss_vec.new_zeros(())
    return (loss_vec * m).sum() / denom.clamp(min=1e-8)


def kd_regression_loss(
    pred: torch.Tensor,
    target_kd_nm: torch.Tensor,
    mask: torch.Tensor,
    kd_mean: float,
    kd_std: float,
) -> tuple[torch.Tensor, float]:
    """Compute Smooth L1 loss on normalized log1p(KD).

    Args:
        pred: [B] predicted normalized KD
        target_kd_nm: [B] raw KD targets in nanomolar
        mask: [B] 1.0 if has_kd_supervision else 0.0
        kd_mean: dataset mean of log1p(KD)
        kd_std: dataset std of log1p(KD)

    Returns:
        (loss_scalar, mae_scalar)
    """
    target = (torch.log1p(target_kd_nm.clamp(min=0.0)) - kd_mean) / max(1e-6, kd_std)
    loss_vec = F.smooth_l1_loss(pred, target, reduction="none")
    loss = _masked_mean(loss_vec, mask)
    mae_vec = torch.abs(pred - target)
    mae = float(_masked_mean(mae_vec, mask).item())
    return loss, mae


def structure_proxy_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Compute Smooth L1 loss for 6D structure proxy vector.

    Args:
        pred: [B, 6] predicted vector
        target: [B, 6] target vector (z-scored at dataset level)
        weight: [B] per-sample structure_loss_weight

    Returns:
        loss_scalar
    """
    loss_vec = F.smooth_l1_loss(pred, target, reduction="none").mean(dim=1)
    mask = torch.ones_like(weight)
    return _masked_mean(loss_vec, mask, weight=weight)
