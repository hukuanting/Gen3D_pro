"""
scheduler.py
============
Cosine decay learning rate scheduler with linear warmup.
"""
from __future__ import annotations
import math
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def get_lr_scheduler(
    optimizer: Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.1,
) -> LambdaLR:
    """Create a LambdaLR with linear warmup and cosine decay.

    Args:
        optimizer: The optimizer to schedule
        total_steps: Total training steps
        warmup_steps: Number of linear warmup steps
        min_lr_ratio: Minimum learning rate as a fraction of base lr

    Returns:
        LambdaLR scheduler instance
    """
    def lr_lambda(step: int) -> float:
        if step < warmup_steps and warmup_steps > 0:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)
