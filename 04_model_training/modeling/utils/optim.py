"""
optim.py
========
Optimizer helpers for consistent parameter grouping.
"""
from __future__ import annotations

from typing import Iterable

import torch.nn as nn


def build_adamw_param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Split parameters into decay and no-decay groups for AdamW."""
    decay_params = []
    no_decay_params = []
    seen = set()

    for module_name, module in model.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            full_name = f"{module_name}.{param_name}" if module_name else param_name

            use_no_decay = (
                param.ndim <= 1
                or param_name.endswith("bias")
                or isinstance(module, (nn.LayerNorm, nn.Embedding, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
            )
            (no_decay_params if use_no_decay else decay_params).append(param)

    return [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
