from __future__ import annotations

import torch
import torch.nn.functional as F

from ..data.generator_data import GENERATOR_VOCAB


def autoregressive_nll_loss(
    logits: torch.Tensor,
    target_tokens: torch.Tensor,
    label_smoothing: float = 0.0,
    pad_token_id: int = GENERATOR_VOCAB["<pad>"],
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    vocab = logits.size(-1)
    flat_logits = logits.reshape(-1, vocab)
    flat_targets = target_tokens.reshape(-1)
    loss = F.cross_entropy(
        flat_logits,
        flat_targets,
        reduction="none",
        ignore_index=pad_token_id,
        label_smoothing=float(label_smoothing),
    ).view_as(target_tokens)
    token_mask = target_tokens.ne(pad_token_id).float()
    seq_loss = (loss * token_mask).sum(dim=1) / token_mask.sum(dim=1).clamp(min=1.0)
    if sample_weight is not None:
        seq_loss = seq_loss * sample_weight.to(seq_loss.device, dtype=seq_loss.dtype)
    return seq_loss.mean()


def conditional_generation_loss(
    logits: torch.Tensor,
    target_tokens: torch.Tensor,
    label_smoothing: float = 0.0,
    sample_weight: torch.Tensor | None = None,
    pad_token_id: int = GENERATOR_VOCAB["<pad>"],
) -> torch.Tensor:
    return autoregressive_nll_loss(
        logits=logits,
        target_tokens=target_tokens,
        label_smoothing=label_smoothing,
        pad_token_id=pad_token_id,
        sample_weight=sample_weight,
    )


def dpo_loss(
    policy_winner_logp: torch.Tensor,
    policy_loser_logp: torch.Tensor,
    ref_winner_logp: torch.Tensor,
    ref_loser_logp: torch.Tensor,
    beta: float = 0.1,
    reward_margin: torch.Tensor | None = None,
) -> torch.Tensor:
    """Direct Preference Optimisation loss.

    Args:
        reward_margin: Optional per-sample weight tensor (soft labels).  When
            provided each pair's loss is scaled by its normalised reward gap so
            that higher-confidence preferences contribute more.  Shape [B].
    """
    delta = (policy_winner_logp - ref_winner_logp) - (policy_loser_logp - ref_loser_logp)
    per_sample_loss = -F.logsigmoid(float(beta) * delta)
    if reward_margin is not None:
        weights = reward_margin.to(per_sample_loss.device, dtype=per_sample_loss.dtype)
        # Normalise so mean weight ≈ 1 — preserves loss scale
        weights = weights / weights.mean().clamp(min=1e-8)
        per_sample_loss = per_sample_loss * weights
    return per_sample_loss.mean()


def structural_regularization_loss(
    logits: torch.Tensor,
    target_tokens: torch.Tensor,
    target_gc_range: tuple[float, float] = (0.30, 0.75),
) -> torch.Tensor:
    """Composition penalty on expected base probabilities at labeled positions.

    This is not a folding or binding energy estimate.
    """
    low, high = target_gc_range
    if not 0 <= low <= high <= 1:
        raise ValueError("Invalid composition range")
    ids = [GENERATOR_VOCAB[base] for base in "ACGT"]
    mask = (target_tokens.unsqueeze(-1) == target_tokens.new_tensor(ids)).any(-1)
    probs = logits[..., ids].float().softmax(-1)
    mass = (probs[..., 1] + probs[..., 2]) * mask
    count = mask.sum(-1)
    expected = mass.sum(-1) / count.clamp_min(1)
    penalty = F.relu(low - expected) + F.relu(expected - high)
    valid = count.gt(0)
    return (penalty * valid).sum() / valid.sum().clamp_min(1)
