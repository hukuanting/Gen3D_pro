"""
protein_tower.py
================
E(n)-equivariant GNN protein site encoder.

Architecture:
    [x_lock ⊕ gate(x_esm)] → input_proj → N × EquivariantMessageLayer → LayerNorm
    → to_dense_batch → mean_pool → site_embedding [hidden_dim]

Design choices:
- ESMProjectionGate: learnable scalar gating of ESM features.
  - ESM2 is pre-projected to 64d (vs x_lock 33d = 2:1 ratio), so gate
    starts at 0.5 and allows up to 1.0 (unlike old 0.1/0.25 when ESM=640d).
- EquivariantMessageLayer: E(n)-equivariant message passing.
  - Coordinate update is equivariant: delta = scalar(edge) * unit_vector
  - Node feature update is invariant (uses pairwise distances + edge_attr)
- ProteinTower composes gate + input_proj + GNN layers + pooling.
"""
from __future__ import annotations
import math

import torch
import torch.nn as nn
from torch_geometric.utils import to_dense_batch

from ..config.model_config import ProteinTowerConfig


# ---------------------------------------------------------------------------
# ESM Projection Gate
# ---------------------------------------------------------------------------

class ESMProjectionGate(nn.Module):
    """Learnable gating of ESM2 features before concatenation with x_lock.

    gate_value() → sigmoid(alpha_logit) * gate_max
    Output: [x_lock | gate_value * proj(x_esm)]
    """

    def __init__(
        self,
        lock_dim: int,
        esm_in_dim: int,
        esm_proj_dim: int,
        gate_init: float = 0.5,
        gate_max: float = 1.0,
    ) -> None:
        super().__init__()
        self.esm_proj_dim = int(max(0, esm_proj_dim))
        self.gate_max = float(max(1e-6, gate_max))
        init_ratio = float(np.clip(gate_init / self.gate_max, 1e-6, 1 - 1e-6))
        self.alpha_logit = nn.Parameter(
            torch.tensor(math.log(init_ratio / (1.0 - init_ratio)), dtype=torch.float32)
        )
        self.esm_proj: nn.Module | None = None
        if esm_in_dim > 0 and self.esm_proj_dim > 0:
            self.esm_proj = nn.Linear(esm_in_dim, self.esm_proj_dim)

    def gate_value(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_logit) * self.gate_max

    def forward(self, x_lock: torch.Tensor, x_esm: torch.Tensor) -> torch.Tensor:
        if self.esm_proj is None or x_esm.size(-1) == 0:
            if self.esm_proj_dim > 0:
                z = torch.zeros((x_lock.size(0), self.esm_proj_dim),
                                dtype=x_lock.dtype, device=x_lock.device)
                return torch.cat([x_lock, z], dim=-1)
            return x_lock
        return torch.cat([x_lock, self.gate_value() * self.esm_proj(x_esm)], dim=-1)


# ---------------------------------------------------------------------------
# E(n)-Equivariant Message Layer
# ---------------------------------------------------------------------------

class EquivariantMessageLayer(nn.Module):
    """Single E(n)-equivariant message passing layer.

    Node features (h) are invariant; coordinates (pos) are equivariant.
    Message:   m_ij = MLP([h_i, h_j, ||r_ij||^2, edge_attr])
    Coord:     delta_i = sum_j (unit_ij * coord_mlp(m_ij))  [equivariant]
    Node:      h_i' = LayerNorm(h_i + node_mlp([h_i, agg_i]))

    This is a simplified version of EGNN (Satorras et al., 2021).
    """

    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float = 0.1,
                 coord_weight: float = 1.0) -> None:
        super().__init__()
        h, e = int(hidden_dim), int(max(0, edge_dim))
        self.coord_weight = float(max(0.0, coord_weight))
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * h + 1 + e, h), nn.GELU(),
            nn.Dropout(float(max(0.0, dropout))),
            nn.Linear(h, h), nn.GELU(),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(h, h // 2), nn.GELU(), nn.Linear(h // 2, 1),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * h, h), nn.GELU(),
            nn.Dropout(float(max(0.0, dropout))),
            nn.Linear(h, h),
        )
        self.norm = nn.LayerNorm(h)

    def forward(
        self,
        h: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if edge_index.numel() == 0:
            return self.norm(h), pos
        src, dst = edge_index[0], edge_index[1]
        rel = pos[dst] - pos[src]
        d2 = (rel * rel).sum(dim=-1, keepdim=True)
        inv_dist = torch.rsqrt(d2.clamp(min=1e-8))
        unit = rel * inv_dist
        if edge_attr is None:
            msg_in = torch.cat([h[src], h[dst], d2], dim=-1)
        else:
            msg_in = torch.cat([h[src], h[dst], d2, edge_attr], dim=-1)
        m = self.edge_mlp(msg_in).to(h.dtype)
        # Equivariant coordinate update
        s = self.coord_mlp(m).to(rel.dtype)
        delta = unit * s * self.coord_weight
        dpos = torch.zeros_like(pos)
        deg = torch.zeros((pos.size(0), 1), dtype=pos.dtype, device=pos.device)
        dpos.index_add_(0, dst, delta)
        deg.index_add_(0, dst, torch.ones((dst.size(0), 1), dtype=pos.dtype, device=pos.device))
        pos = pos + dpos / deg.clamp(min=1.0)
        # Invariant node update
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, m)
        h_new = self.node_mlp(torch.cat([h, agg], dim=-1))
        h = self.norm(h + h_new)
        return h, pos


# ---------------------------------------------------------------------------
# Protein Tower
# ---------------------------------------------------------------------------

class ProteinTower(nn.Module):
    """Full protein site encoder: ESM gate → GNN → mean pool → site embedding.

    Output shape: [B, hidden_dim]
    """

    def __init__(self, cfg: ProteinTowerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        # Fused input dimension after ESM gating
        self._esm_proj_dim = cfg.esm_proj_dim if cfg.esm_feature_dim > 0 else 0
        fused_dim = cfg.lock_feature_dim + self._esm_proj_dim

        self.gate = ESMProjectionGate(
            lock_dim=cfg.lock_feature_dim,
            esm_in_dim=cfg.esm_feature_dim,
            esm_proj_dim=self._esm_proj_dim,
            gate_init=cfg.esm_gate_init,
            gate_max=cfg.esm_gate_max,
        )
        self.input_proj = nn.Sequential(
            nn.Linear(fused_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.layers = nn.ModuleList([
            EquivariantMessageLayer(
                hidden_dim=cfg.hidden_dim,
                edge_dim=cfg.edge_dim,
                dropout=cfg.dropout,
                coord_weight=cfg.coord_weight,
            )
            for _ in range(cfg.num_layers)
        ])
        self.final_norm = nn.LayerNorm(cfg.hidden_dim)

    @property
    def out_dim(self) -> int:
        return self.cfg.hidden_dim

    def encode(
        self,
        x_lock: torch.Tensor,
        x_esm: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        lock_scale: float = 1.0,
        esm_scale: float = 1.0,
    ) -> torch.Tensor:
        """Encode a batched protein graph to per-graph site embeddings (mean-pooled).

        Returns:
            site_emb: [B, hidden_dim] — one embedding per graph.
            Used by the scorer / discriminator pathway.
        """
        x = self.gate(x_lock * lock_scale, x_esm * esm_scale)
        h = self.input_proj(x)
        for layer in self.layers:
            h, pos = layer(h, pos, edge_index, edge_attr=edge_attr)
        h = self.final_norm(h)
        # Mean pool over nodes in each graph
        dense, mask = to_dense_batch(h, batch)  # [B, max_N, H]
        site_emb = (dense * mask.unsqueeze(-1).float()).sum(dim=1) / \
                   mask.sum(dim=1, keepdim=True).float().clamp(min=1.0)
        return site_emb

    def encode_dense(
        self,
        x_lock: torch.Tensor,
        x_esm: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        lock_scale: float = 1.0,
        esm_scale: float = 1.0,
        max_nodes: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """W1: Encode to per-node embeddings (no mean-pool), for generator cross-attention.

        Args:
            max_nodes: If > 0, truncate each graph to this many nodes.  Set via
                       GeneratorConfig.site_max_nodes.  0 means no truncation.

        Returns:
            dense:  [B, N_max, hidden_dim]  — padded per-node embeddings
            mask:   [B, N_max]              — True for valid (non-padded) nodes
        """
        x = self.gate(x_lock * lock_scale, x_esm * esm_scale)
        h = self.input_proj(x)
        for layer in self.layers:
            h, pos = layer(h, pos, edge_index, edge_attr=edge_attr)
        h = self.final_norm(h)
        dense, mask = to_dense_batch(h, batch)  # [B, N_max, H], [B, N_max]
        if max_nodes > 0 and dense.size(1) > max_nodes:
            dense = dense[:, :max_nodes, :]
            mask = mask[:, :max_nodes]
        return dense, mask

    def forward(self, graph_batch: dict, lock_scale: float = 1.0, esm_scale: float = 1.0) -> torch.Tensor:
        """Convenience wrapper accepting the collator output dict. Returns mean-pooled [B, H]."""
        return self.encode(
            x_lock=graph_batch["x_lock"],
            x_esm=graph_batch["x_esm"],
            pos=graph_batch["pos"],
            edge_index=graph_batch["edge_index"],
            edge_attr=graph_batch["edge_attr"],
            batch=graph_batch["batch"],
            lock_scale=lock_scale,
            esm_scale=esm_scale,
        )


# numpy needed for ESMProjectionGate init
import numpy as np  # noqa: E402 — placed after class to keep class readble
