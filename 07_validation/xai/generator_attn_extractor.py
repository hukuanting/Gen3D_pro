from __future__ import annotations

from types import MethodType
from typing import Any

import torch
import torch.nn as nn


class CrossAttentionExtractor:
    """Context manager that captures nn.MultiheadAttention cross-attention weights."""

    def __init__(self, model: nn.Module, module_name_fragment: str = "cross_attn"):
        self.model = model
        self.module_name_fragment = module_name_fragment
        self._hooks: list[Any] = []
        self._patched: list[tuple[nn.Module, Any]] = []
        self._attn_maps: list[torch.Tensor] = []

    def _hook(self, _module, _inputs, output):
        if isinstance(output, tuple) and len(output) >= 2 and output[1] is not None:
            attn = output[1].detach().cpu()
            if attn.ndim == 3:
                attn = attn.unsqueeze(1)
            self._attn_maps.append(attn)

    @staticmethod
    def _wrap_forward(module: nn.MultiheadAttention):
        original = module.forward

        def wrapped(self, *args, **kwargs):
            kwargs["need_weights"] = True
            kwargs["average_attn_weights"] = False
            return original(*args, **kwargs)

        return MethodType(wrapped, module), original

    def __enter__(self):
        self._attn_maps = []
        for name, module in self.model.named_modules():
            if self.module_name_fragment in name and isinstance(module, nn.MultiheadAttention):
                wrapped, original = self._wrap_forward(module)
                module.forward = wrapped
                self._patched.append((module, original))
                self._hooks.append(module.register_forward_hook(self._hook))
        if not self._hooks:
            raise RuntimeError(f"No nn.MultiheadAttention module matched {self.module_name_fragment!r}.")
        return self

    def __exit__(self, *args):
        for hook in self._hooks:
            hook.remove()
        for module, original in self._patched:
            module.forward = original
        self._hooks = []
        self._patched = []

    def get_aggregated_heatmap(self) -> torch.Tensor:
        if not self._attn_maps:
            raise RuntimeError("No cross-attention maps captured.")
        per_forward = []
        for attn in self._attn_maps:
            # [B, H, T, S] -> [T, S], averaged over batch and heads.
            per_forward.append(attn.float().mean(dim=(0, 1)))
        # Autoregressive generate calls full-prefix forward. Keep the newest query row
        # from each layer call, then average layers for each generation step.
        layers_per_step = len({name for name, m in self.model.named_modules() if self.module_name_fragment in name and isinstance(m, nn.MultiheadAttention)})
        steps = []
        for i in range(0, len(per_forward), layers_per_step):
            group = per_forward[i:i + layers_per_step]
            if len(group) == layers_per_step:
                steps.append(torch.stack([g[-1] for g in group], dim=0).mean(dim=0))
        return torch.stack(steps, dim=0)

