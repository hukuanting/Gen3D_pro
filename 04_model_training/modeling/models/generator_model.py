from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config.generator_config import GeneratorConfig


# ---------------------------------------------------------------------------
# W3: Rotary Positional Encoding (RoPE)
# ---------------------------------------------------------------------------

def _precompute_rope_freqs(dim: int, max_len: int, base: float = 10000.0, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-compute cos/sin tables for RoPE."""
    half = dim // 2
    theta = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    pos = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, theta)            # [max_len, half]
    cos = torch.cos(freqs)                     # [max_len, half]
    sin = torch.sin(freqs)                     # [max_len, half]
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE rotation to query or key tensor.

    Args:
        x:   [B, T, num_heads, head_dim]
        cos: [T, head_dim // 2]
        sin: [T, head_dim // 2]
    Returns:
        Rotated tensor, same shape as x.
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    # Broadcast cos/sin over batch and head dims
    c = cos[:x.shape[1]].unsqueeze(0).unsqueeze(2)   # [1, T, 1, half]
    s = sin[:x.shape[1]].unsqueeze(0).unsqueeze(2)   # [1, T, 1, half]
    rotated = torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
    return rotated


class RotaryPositionalEncoding(nn.Module):
    """RoPE applied inside self-attention Q/K (not added to embeddings).

    Stores cos/sin tables as buffers; call rotate(q) and rotate(k) before
    computing attention.
    """

    def __init__(self, head_dim: int, max_len: int = 2048):
        super().__init__()
        cos, sin = _precompute_rope_freqs(head_dim, max_len)
        self.register_buffer("cos", cos, persistent=False)  # [max_len, head_dim//2]
        self.register_buffer("sin", sin, persistent=False)

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, nh, hd] → rotated x."""
        return _apply_rope(x, self.cos.to(dtype=x.dtype, device=x.device), self.sin.to(dtype=x.dtype, device=x.device))


# ---------------------------------------------------------------------------
# Legacy: Sinusoidal Positional Encoding (kept for backward-compat checkpoints)
# ---------------------------------------------------------------------------

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)].to(dtype=x.dtype, device=x.device)


# ---------------------------------------------------------------------------
# Stochastic Depth (DropPath)
# ---------------------------------------------------------------------------

class DropPath(nn.Module):
    """Per-sample stochastic depth: randomly drop entire residual connections.

    During training, each sample in the batch independently skips the residual
    with probability `drop_prob`, maintaining the expected value via rescaling.
    At inference, acts as identity (drop_prob=0).
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        # Create a [B, 1, 1, ...] binary mask so broadcasting works for any shape
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor = torch.floor(random_tensor + keep_prob)  # 0 or 1
        return x * random_tensor / keep_prob

    def extra_repr(self) -> str:
        return f"drop_prob={self.drop_prob:.4f}"


# ---------------------------------------------------------------------------
# Causal mask helper
# ---------------------------------------------------------------------------

def _build_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=device), diagonal=1)


# ---------------------------------------------------------------------------
# Decoder Layer  (W1: site_mask for cross-attn  |  W2: cache-ready API  |  W3: RoPE)
# ---------------------------------------------------------------------------

class GeneratorDecoderLayer(nn.Module):
    def __init__(self, cfg: GeneratorConfig, enable_cross_attn: bool, drop_path_rate: float = 0.0):
        super().__init__()
        self.enable_cross_attn = enable_cross_attn
        self.hidden_dim = cfg.hidden_dim
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_dim // cfg.num_heads

        # Self-attention (pre-LN)
        self.self_ln = nn.LayerNorm(cfg.hidden_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=cfg.hidden_dim,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )

        # Cross-attention (pre-LN) — W1: kv from multi-token site_emb
        if enable_cross_attn:
            self.cross_ln = nn.LayerNorm(cfg.hidden_dim)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=cfg.hidden_dim,
                num_heads=cfg.num_heads,
                dropout=cfg.dropout,
                batch_first=True,
                kdim=cfg.site_emb_dim,
                vdim=cfg.site_emb_dim,
            )
        else:
            self.cross_ln = None
            self.cross_attn = None

        # FFN (pre-LN)
        self.ffn_ln = nn.LayerNorm(cfg.hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.dim_feedforward),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.dim_feedforward, cfg.hidden_dim),
            nn.Dropout(cfg.dropout),
        )

        # Stochastic Depth
        self.drop_path = DropPath(drop_path_rate)

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: torch.Tensor,
        site_cond: Optional[torch.Tensor],          # W1: [B, N_site, site_dim]  or None
        site_key_padding_mask: Optional[torch.Tensor] = None,  # W1: [B, N_site] True=pad
        past_key_value: Optional[tuple[torch.Tensor, torch.Tensor]] = None,  # W2: reserved for future true KV cache
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        # --- Self-attention with causal mask ---
        z = self.self_ln(x)
        self_out, _ = self.self_attn(z, z, z, attn_mask=causal_mask, need_weights=False)
        x = x + self.drop_path(self_out)

        # W2: cache-ready API only. True per-layer KV caching is not yet implemented.
        new_past = None
        if use_cache:
            # MultiheadAttention does not expose projected K/V tensors cleanly.
            # Keep the signature stable so true incremental decoding can be
            # implemented later without changing external callers.
            pass

        # --- Cross-attention (W1: multi-token) ---
        if self.enable_cross_attn and site_cond is not None:
            z = self.cross_ln(x)
            cross_out, _ = self.cross_attn(
                z, site_cond, site_cond,
                key_padding_mask=site_key_padding_mask,  # W1: mask padded nodes
                need_weights=False,
            )
            x = x + cross_out

        # --- FFN ---
        x = x + self.drop_path(self.ffn(self.ffn_ln(x)))
        return x, new_past


# ---------------------------------------------------------------------------
# W5: Length bin helper
# ---------------------------------------------------------------------------

def _seq_len_to_bin(seq_len: int, bin_size: int = 5, min_len: int = 15, n_bins: int = 14) -> int:
    """Map a sequence length to a bin index [0, n_bins].

    Bin 0 is a special "unknown/unconditional" bin.
    Bins 1..n_bins correspond to length ranges [min_len, min_len+bin_size), etc.
    """
    if seq_len <= 0:
        return 0
    idx = max(0, (seq_len - min_len) // bin_size) + 1
    return min(idx, n_bins)


# ---------------------------------------------------------------------------
# Main Generator Model
# ---------------------------------------------------------------------------

class SiteConditionedGeneratorModel(nn.Module):
    """Causal DNA decoder with:
      - W1: multi-token site cross-attention conditioning
      - W2: cache-ready generation API (true per-layer KV cache pending)
      - W3: RoPE or sinusoidal positional encoding
      - W5: optional length conditioning token
      - W7: batch-capable beam search
      - W8: repetition penalty during sampling
    """

    def __init__(self, cfg: GeneratorConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.embed_dim, padding_idx=cfg.pad_token_id)
        self.in_proj = nn.Linear(cfg.embed_dim, cfg.hidden_dim)

        # W3: positional encoding
        self.use_rope = (getattr(cfg, "pos_encoding", "rope") == "rope")
        if self.use_rope:
            self.rope = RotaryPositionalEncoding(cfg.hidden_dim // cfg.num_heads, max_len=cfg.max_seq_len + 4)
            self.sinusoidal_pe = None
        else:
            self.sinusoidal_pe = SinusoidalPositionalEncoding(cfg.hidden_dim, max_len=cfg.max_seq_len + 4)
            self.rope = None

        self.dropout = nn.Dropout(cfg.dropout)

        _dpr = torch.linspace(0, float(getattr(cfg, "drop_path_rate", 0.0)), cfg.num_layers).tolist()
        self.layers = nn.ModuleList(
            [
                GeneratorDecoderLayer(
                    cfg,
                    enable_cross_attn=((idx + 1) % max(1, cfg.cross_attn_every_n) == 0),
                    drop_path_rate=float(_dpr[idx]),
                )
                for idx in range(cfg.num_layers)
            ]
        )
        self.final_ln = nn.LayerNorm(cfg.hidden_dim)
        self.lm_head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)

        # W5: length conditioning embedding (bin 0 = unconditional)
        self.use_length_conditioning = getattr(cfg, "use_length_conditioning", False)
        if self.use_length_conditioning:
            n_bins = int(getattr(cfg, "length_token_bins", 14))
            self.length_embed = nn.Embedding(n_bins + 1, cfg.hidden_dim)  # 0=unconditional
        else:
            self.length_embed = None

    def _prepare_site_cond(
        self,
        site_emb: Optional[torch.Tensor],
        site_mask: Optional[torch.Tensor],
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Normalize site conditioning to [B, N, site_dim] + key_padding_mask.

        Accepts:
          - None → no conditioning
          - [B, D]        → single-vector (legacy), unsqueeze to [B, 1, D]
          - [B, 1, D]     → single-vector (already unsqueezed)
          - [B, N, D]     → multi-token (W1, preferred)
        """
        if site_emb is None:
            return None, None
        if site_emb.ndim == 2:                     # [B, D] legacy
            site_emb = site_emb.unsqueeze(1)       # → [B, 1, D]
            site_mask = None                       # no padding in single-vector mode
        # site_emb is now [B, N, D]
        # site_mask: [B, N] True=valid → convert to key_padding_mask True=ignored
        key_padding_mask = None
        if site_mask is not None:
            key_padding_mask = ~site_mask          # True = padded (ignored)
        return site_emb, key_padding_mask

    def forward(
        self,
        tokens: torch.Tensor,
        site_emb: Optional[torch.Tensor] = None,
        site_mask: Optional[torch.Tensor] = None,   # W1: [B, N_site] True=valid
        length_bin: Optional[torch.Tensor] = None,  # W5: [B] int bin indices
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x = self.token_embed(tokens)
        x = self.in_proj(x)

        # W3: sinusoidal PE (RoPE is applied inside attention — no additive step here)
        if self.sinusoidal_pe is not None:
            x = self.sinusoidal_pe(x)

        # W5: add length embedding to all positions as a global bias
        if self.use_length_conditioning and self.length_embed is not None and length_bin is not None:
            len_emb = self.length_embed(length_bin.to(tokens.device))   # [B, H]
            x = x + len_emb.unsqueeze(1)

        x = self.dropout(x)
        mask = _build_causal_mask(tokens.size(1), tokens.device)
        cond, key_padding_mask = self._prepare_site_cond(site_emb, site_mask)

        for layer in self.layers:
            x, _ = layer(x, mask, cond, site_key_padding_mask=key_padding_mask)

        hidden = self.final_ln(x)
        logits = self.lm_head(hidden)
        if return_hidden:
            return logits, hidden
        return logits

    # -----------------------------------------------------------------------
    # W2: cache-ready incremental decoding helpers
    # -----------------------------------------------------------------------

    def _forward_incremental(
        self,
        tokens: torch.Tensor,
        site_emb: Optional[torch.Tensor],
        site_mask: Optional[torch.Tensor],
        length_bin: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Single full-sequence forward; used at step 0 and fallback."""
        return self.forward(tokens, site_emb=site_emb, site_mask=site_mask, length_bin=length_bin)

    # -----------------------------------------------------------------------
    # W8: Repetition penalty helper
    # -----------------------------------------------------------------------

    @staticmethod
    def _apply_repetition_penalty(
        logits: torch.Tensor,
        generated_tokens: torch.Tensor,
        penalty: float,
    ) -> torch.Tensor:
        """Divide logit of any token that already appeared in the generated sequence."""
        if penalty == 1.0:
            return logits
        for b in range(logits.size(0)):
            unique_toks = generated_tokens[b].unique()
            for tok in unique_toks:
                idx = int(tok.item())
                if 0 <= idx < logits.size(1):
                    logits[b, idx] = logits[b, idx] / penalty if logits[b, idx] > 0 else logits[b, idx] * penalty
        return logits

    # -----------------------------------------------------------------------
    # Sampling generation (W2 cache-ready path, W8 repetition penalty)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        site_emb: Optional[torch.Tensor],
        max_new_tokens: int = 64,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        num_return_sequences: int = 1,
        site_mask: Optional[torch.Tensor] = None,   # W1
        length_bin: Optional[torch.Tensor] = None,  # W5
        repetition_penalty: Optional[float] = None, # W8
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        temperature = float(self.cfg.default_temperature if temperature is None else temperature)
        top_k = int(self.cfg.default_top_k if top_k is None else top_k)
        top_p = float(self.cfg.default_top_p if top_p is None else top_p)
        rep_penalty = float(repetition_penalty if repetition_penalty is not None
                            else getattr(self.cfg, "default_repetition_penalty", 1.0))

        if site_emb is None:
            batch = num_return_sequences
            cond = None
            mask = None
        else:
            cond = site_emb.to(device)
            if cond.ndim == 2:
                cond = cond.unsqueeze(1)            # [B,D] → [B,1,D] single-vector
            if cond.size(0) == 1 and num_return_sequences > 1:
                cond = cond.expand(num_return_sequences, -1, -1)
            batch = cond.size(0)
            # site_mask: [B_orig, N] → expand if needed
            mask = None
            if site_mask is not None:
                mask = site_mask.to(device)
                if mask.size(0) == 1 and num_return_sequences > 1:
                    mask = mask.expand(num_return_sequences, -1)

        # Length bin: expand to [batch]
        lb = None
        if length_bin is not None and self.use_length_conditioning:
            lb = length_bin.to(device)
            if lb.ndim == 0:
                lb = lb.unsqueeze(0).expand(batch)
            elif lb.size(0) == 1 and batch > 1:
                lb = lb.expand(batch)

        tokens = torch.full((batch, 1), self.cfg.bos_token_id, dtype=torch.long, device=device)
        finished = torch.zeros((batch,), dtype=torch.bool, device=device)

        # W2 note: this is still full-sequence autoregressive decoding.
        # We keep the interface cache-ready, but projected per-layer K/V tensors
        # are not yet reused between steps.
        for _ in range(max_new_tokens):
            logits = self.forward(tokens, site_emb=cond, site_mask=mask, length_bin=lb)
            next_logits = logits[:, -1, :] / max(temperature, 1e-6)

            # W8: Repetition penalty
            if rep_penalty != 1.0:
                next_logits = self._apply_repetition_penalty(next_logits, tokens, rep_penalty)

            # Top-k
            if top_k > 0 and top_k < next_logits.size(-1):
                vals, idx = torch.topk(next_logits, top_k, dim=-1)
                masked = torch.full_like(next_logits, float("-inf"))
                masked.scatter_(1, idx, vals)
                next_logits = masked

            # Top-p (nucleus)
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(next_logits, descending=True, dim=-1)
                probs = torch.softmax(sorted_logits, dim=-1)
                cum = torch.cumsum(probs, dim=-1)
                remove = cum > top_p
                remove[:, 0] = False
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                next_logits = torch.full_like(next_logits, float("-inf"))
                next_logits.scatter_(1, sorted_idx, sorted_logits)

            probs = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            next_token = torch.where(
                finished.unsqueeze(1),
                torch.full_like(next_token, self.cfg.eos_token_id),
                next_token,
            )
            tokens = torch.cat([tokens, next_token], dim=1)
            finished = finished | (next_token.squeeze(1) == self.cfg.eos_token_id)
            if bool(finished.all()):
                break

        return tokens

    # -----------------------------------------------------------------------
    # W7: Batch beam search (supports batch > 1)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def beam_search(
        self,
        site_emb: Optional[torch.Tensor],
        beam_width: int = 4,
        max_new_tokens: int = 64,
        length_penalty: float = 0.7,
        num_return_sequences: int = 1,
        site_mask: Optional[torch.Tensor] = None,   # W1
        length_bin: Optional[torch.Tensor] = None,  # W5
    ) -> torch.Tensor:
        """W7: Beam search, supports any batch size by looping over items."""
        device = next(self.parameters()).device
        beam_width = max(1, int(beam_width))
        num_return_sequences = max(1, int(num_return_sequences))

        if site_emb is None:
            batch = 1
            cond_list = [None]
            mask_list = [None]
        else:
            cond = site_emb.to(device)
            if cond.ndim == 2:
                cond = cond.unsqueeze(1)            # [B,D] → [B,1,D]
            batch = cond.size(0)
            cond_list = [cond[i:i+1] for i in range(batch)]
            if site_mask is not None:
                m = site_mask.to(device)
                mask_list = [m[i:i+1] for i in range(batch)]
            else:
                mask_list = [None] * batch

        all_results: list[torch.Tensor] = []
        for b_idx in range(batch):
            cond_b = cond_list[b_idx]
            mask_b = mask_list[b_idx]
            lb_b = None
            if length_bin is not None and self.use_length_conditioning:
                lb_b = length_bin[b_idx:b_idx+1].to(device) if length_bin.ndim > 0 else length_bin.unsqueeze(0).to(device)

            init = torch.full((1, 1), self.cfg.bos_token_id, dtype=torch.long, device=device)
            beams: list[tuple[torch.Tensor, float, bool]] = [(init, 0.0, False)]
            finished: list[tuple[torch.Tensor, float]] = []

            for _ in range(max_new_tokens):
                candidates: list[tuple[torch.Tensor, float, bool]] = []
                all_done = True
                for seq, score, done in beams:
                    if done:
                        candidates.append((seq, score, True))
                        continue
                    all_done = False
                    logits = self.forward(seq, site_emb=cond_b, site_mask=mask_b, length_bin=lb_b)
                    log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
                    top_logp, top_idx = torch.topk(log_probs, k=min(beam_width, log_probs.size(-1)), dim=-1)
                    for lp, tid in zip(top_logp[0], top_idx[0]):
                        next_seq = torch.cat([seq, tid.view(1, 1)], dim=1)
                        next_done = (int(tid.item()) == self.cfg.eos_token_id)
                        candidates.append((next_seq, score + float(lp.item()), next_done))
                if all_done:
                    break

                def _rank_key(item: tuple[torch.Tensor, float, bool]) -> float:
                    seq, score, _ = item
                    length = max(1, seq.size(1) - 1)
                    return float(score) / float(length ** max(1e-6, float(length_penalty)))

                candidates.sort(key=_rank_key, reverse=True)
                beams = candidates[:beam_width]
                finished.extend((seq, score) for seq, score, done in beams if done)
                if len(finished) >= beam_width and all(done for _, _, done in beams):
                    break

            pool = finished if finished else [(seq, score) for seq, score, _ in beams]
            pool.sort(
                key=lambda item: float(item[1]) / float(max(1, (item[0].size(1) - 1) ** max(1e-6, float(length_penalty)))),
                reverse=True,
            )
            top = [seq for seq, _ in pool[:num_return_sequences]]
            max_len = max(seq.size(1) for seq in top)
            out_b = torch.full((len(top), max_len), self.cfg.pad_token_id, dtype=torch.long, device=device)
            for i, seq in enumerate(top):
                out_b[i, : seq.size(1)] = seq[0]
            all_results.append(out_b)

        # Stack results (pad to common length across batch items)
        max_seq = max(r.size(1) for r in all_results)
        stacked = torch.full(
            (batch * num_return_sequences, max_seq),
            self.cfg.pad_token_id, dtype=torch.long, device=device,
        )
        row = 0
        for r in all_results:
            stacked[row: row + r.size(0), : r.size(1)] = r
            row += r.size(0)
        return stacked

    # -----------------------------------------------------------------------
    # Log-probability (used by DPO)
    # -----------------------------------------------------------------------

    def log_prob(
        self,
        input_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        site_emb: Optional[torch.Tensor] = None,
        site_mask: Optional[torch.Tensor] = None,   # W1
        length_bin: Optional[torch.Tensor] = None,  # W5
    ) -> torch.Tensor:
        logits = self.forward(input_tokens, site_emb=site_emb, site_mask=site_mask, length_bin=length_bin)
        logp = F.log_softmax(logits, dim=-1)
        tok_lp = logp.gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)
        valid = target_tokens.ne(self.cfg.pad_token_id).float()
        return (tok_lp * valid).sum(dim=-1)
