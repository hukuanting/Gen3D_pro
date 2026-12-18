"""
ema.py
======
EMA teacher utilities for stable representation targets.
"""
from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn as nn


class EMATeacher:
    """Exponential moving average copy of the online model."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.model = deepcopy(model)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, online_model: nn.Module) -> None:
        one_minus_decay = 1.0 - self.decay
        for ema_param, online_param in zip(self.model.parameters(), online_model.parameters()):
            ema_param.data.mul_(self.decay).add_(online_param.data, alpha=one_minus_decay)
        for ema_buffer, online_buffer in zip(self.model.buffers(), online_model.buffers()):
            ema_buffer.copy_(online_buffer)

    def to(self, device: torch.device | str) -> "EMATeacher":
        self.model.to(device)
        return self

    def state_dict(self) -> dict:
        return self.model.state_dict()

    def load_state_dict(self, state_dict: dict) -> None:
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()
