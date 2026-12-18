"""
dna_tower.py
============
Bidirectional Transformer encoder for aptamer DNA sequences.

Architecture:
    Token Emb + Sinusoidal PE → N × TransformerEncoderLayer (no causal mask)
    → Attention Pooling → Fold Feature Projection → concat → dna_embedding

Design choices:
- Bidirectional: matching requires full context. No causal mask is used!
- Sinusoidal PE: enables generalization to arbitrary lengths without extra parameters.
  Robust for sequences <15nt and >80nt.
- Padding mask: `src_key_padding_mask` is strictly applied so PAD tokens are ignored.
- NT Attention extraction: the last layer's self-attention weights are extracted and
  returned to be used for nucleotide-level contact supervision.
"""
from __future__ import annotations
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config.model_config import DNATowerConfig


# ---------------------------------------------------------------------------
# Sinusoidal Positional Encoding
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding.

    Supports arbitrary sequence lengths up to max_len.
    Does not introduce any trainable parameters.
    """
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Add batch dimension: [1, max_len, d_model]
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, L, D]
        Returns:
            [B, L, D] with positional encoding added.
        """
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


# ---------------------------------------------------------------------------
# Attention Pooling
# ---------------------------------------------------------------------------

class AttentionPooling(nn.Module):
    """Pools variable-length sequence into fixed-dim vector using learned attention."""
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x: [B, L, D]
            mask: [B, L] boolean mask where True = VALID (keep). Note this is flipped
                  compared to PyTorch's src_key_padding_mask.
        Returns:
            [B, D]
        """
        weights = self.attn(x).squeeze(-1)  # [B, L]
        if mask is not None:
            no_valid = ~mask.any(dim=-1, keepdim=True)
            # Use a finite negative value (-1e4) that avoids Half (FP16) overflow
            # while still acting as -inf for softmax.
            weights = weights.masked_fill(~mask, -1e4)
        else:
            no_valid = None
        alpha = F.softmax(weights, dim=-1)  # [B, L]
        if mask is not None:
            alpha = alpha.masked_fill(~mask, 0.0)
            if no_valid is not None:
                alpha = torch.where(no_valid, torch.zeros_like(alpha), alpha)
        # Weighted sum: [B, D]
        return (x * alpha.unsqueeze(-1)).sum(dim=1)


# ---------------------------------------------------------------------------
# DNA Tower
# ---------------------------------------------------------------------------

class TransformerDNAEncoder(nn.Module):
    """Bidirectional Transformer encoder for DNA sequences."""

    def __init__(self, cfg: DNATowerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(
            num_embeddings=cfg.vocab_size,
            embedding_dim=cfg.embed_dim,
            padding_idx=0,
        )
        self.pe = PositionalEncoding(cfg.embed_dim, max_len=cfg.max_seq_len)

        # We must use pre-norm and batch_first=True
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=cfg.num_layers,
            norm=nn.LayerNorm(cfg.hidden_dim),
        )

        self.pool = AttentionPooling(cfg.hidden_dim)

        # Auxiliary folding features pathway
        self.fold_proj: nn.Module | None = None
        if cfg.fold_feat_dim > 0 and cfg.fold_proj_dim > 0:
            self.fold_proj = nn.Sequential(
                nn.Linear(cfg.fold_feat_dim, cfg.fold_proj_dim),
                nn.GELU(),
                nn.Linear(cfg.fold_proj_dim, cfg.fold_proj_dim),
            )

    @property
    def out_dim(self) -> int:
        return self.cfg.out_dim

    def encode(
        self,
        tokens: torch.Tensor,
        lengths: torch.Tensor,
        fold_features: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """
        Encode a batch of DNA sequences.

        Args:
            tokens: [B, L] padded token ids
            lengths: [B] valid lengths
            fold_features: [B, fold_feat_dim] auxiliary fold features
            return_attn: if True, returns attention weights for NT supervision

        Returns:
            dna_emb: [B, out_dim]
            nt_attn: [B, L] if return_attn else None. Averaged self-attention weights
                     from the last layer, pooled across heads.
            sequence_features: [B, L, D] raw transformer output
        """
        B, L = tokens.size()

        # Handle empty sequences gracefully
        if L == 0:
            null_emb = torch.zeros(B, self.out_dim, device=tokens.device)
            return null_emb, None, None

        # Masking: PyTorch transformer expects True = PADDING (ignore)
        # Create a boolean tensor where True means padded.
        max_len = L
        pos_idx = torch.arange(max_len, device=tokens.device).unsqueeze(0).expand(B, max_len)
        src_key_padding_mask = pos_idx >= lengths.unsqueeze(-1)  # [B, L], True for padding

        # Embed & add pos encoding
        x = self.embed(tokens)  # [B, L, D]
        x = self.pe(x)          # [B, L, D]

        # PyTorch standard TransformerEncoder does not easily return attention maps
        # without hooking. We will manually run the layers so we can extract attn from
        # the last layer if requested.
        nt_attn = None
        for i, layer in enumerate(self.transformer.layers):
            if return_attn and i == len(self.transformer.layers) - 1:
                # We need attention weights from the last layer.
                # TransformerEncoderLayer does not expose it. We reproduce its forward logic.
                x_norm = layer.norm1(x)

                # PyTorch generic MHA signature:
                # (query, key, value, key_padding_mask=..., need_weights=..., average_attn_weights=...)
                attn_out, attn_weights = layer.self_attn(
                    x_norm, x_norm, x_norm,
                    key_padding_mask=src_key_padding_mask,
                    need_weights=True,
                    average_attn_weights=True, # Averages over heads -> [B, L, L]
                )
                x = x + layer.dropout1(attn_out)
                x = x + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(x))))))
                # For NT supervision, we want the attention on each base. We'll simply sum over the queries (axis=1)
                # to get how much attention each base *received*, then normalize to sum=1.
                # attn_weights is [B, tgt_len, src_len] = [B, L, L]
                attn_sum = attn_weights.sum(dim=1)  # [B, L]
                # Re-mask padding
                valid_mask = ~src_key_padding_mask  # True = valid
                attn_sum = attn_sum.masked_fill(~valid_mask, 0.0)
                # Normalize
                denom = attn_sum.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                nt_attn = attn_sum / denom
            else:
                x = layer(x, src_key_padding_mask=src_key_padding_mask)

        # Final norm
        if self.transformer.norm is not None:
            x = self.transformer.norm(x)  # [B, L, D]
        seq_features = x

        # Attention pooling (pooling wants True = VALID)
        valid_mask = ~src_key_padding_mask  # [B, L]
        pooled = self.pool(x, mask=valid_mask)  # [B, D]

        # Auxiliary features
        if self.fold_proj is not None and fold_features is not None:
            if fold_features.size(-1) > 0:
                aux = self.fold_proj(fold_features)
                pooled = torch.cat([pooled, aux], dim=-1)
            else:
                z = torch.zeros((B, self.cfg.fold_proj_dim), dtype=pooled.dtype, device=pooled.device)
                pooled = torch.cat([pooled, z], dim=-1)

        return pooled, nt_attn, seq_features
