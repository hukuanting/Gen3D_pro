"""Experimental parent-level objectives. Keep independent of released checkpoints."""
import torch


def parent_marginal_nll(site_log_prob, parent_index):
    """Average the negative log of a uniform mixture over each parent's sites.

    Pass summed sequence log probabilities, not length-normalized losses.
    Each batch must contain all candidate sites for every included parent.
    This hypothesis only applies to alternative, uncertain site assignments.
    """
    if site_log_prob.ndim != 1 or parent_index.shape != site_log_prob.shape or not site_log_prob.numel():
        raise ValueError("Expected two aligned, nonempty vectors")
    if parent_index.dtype != torch.long or not torch.isfinite(site_log_prob).all():
        raise ValueError("Expected integer parent IDs and finite log probabilities")
    if (site_log_prob > 0).any():
        raise ValueError("Log probabilities cannot be positive")
    _, inverse, counts = torch.unique(parent_index, return_inverse=True, return_counts=True)
    values = site_log_prob.double() if site_log_prob.dtype == torch.float64 else site_log_prob.float()
    maxima = values.new_full(counts.shape, -torch.inf)
    maxima.scatter_reduce_(0, inverse, values.detach(), reduce="amax")
    sums = values.new_zeros(counts.shape).scatter_add_(0, inverse, (values-maxima[inverse]).exp())
    return -(maxima + (sums/counts).log()).mean()
