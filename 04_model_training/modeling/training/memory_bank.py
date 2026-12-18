"""
memory_bank.py
==============
FIFO memory bank for historical DNA representations in InfoNCE loss.
"""
from __future__ import annotations
import torch


class MemoryBank:
    """FIFO queue to store historically encoded sequence projections.
    Provides negatives for contrastive seq-map InfoNCE learning.
    """
    def __init__(self, size: int, dim: int, device: torch.device | str):
        self.size = max(1, size)
        self.dim = dim
        self.device = torch.device(device)
        self.bank = torch.zeros((0, dim), dtype=torch.float32, device=self.device)

    def reset(self) -> None:
        """Clear memory bank for start of epoch."""
        self.bank = torch.zeros((0, self.dim), dtype=torch.float32, device=self.device)

    def push(self, x: torch.Tensor) -> None:
        """Add new detached representations to bank, preserving chronological order."""
        if x.size(-1) != self.dim:
            return
        x_det = x.detach().to(self.device).float()
        if self.bank.size(0) == 0:
            self.bank = x_det
        else:
            self.bank = torch.cat([self.bank, x_det], dim=0)
        if self.bank.size(0) > self.size:
            self.bank = self.bank[-self.size :]

    def get(self) -> torch.Tensor:
        """Return the current memory bank keys [N, D]."""
        return self.bank
