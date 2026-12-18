from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_rdrop_loss(logits1: torch.Tensor, logits2: torch.Tensor) -> torch.Tensor:
    """Symmetric KL divergence between two stochastic forward logits."""
    p1 = F.log_softmax(logits1, dim=-1)
    p2 = F.log_softmax(logits2, dim=-1)
    q1 = p1.exp()
    q2 = p2.exp()
    kl_12 = F.kl_div(p1, q2, reduction="batchmean")
    kl_21 = F.kl_div(p2, q1, reduction="batchmean")
    return 0.5 * (kl_12 + kl_21)
