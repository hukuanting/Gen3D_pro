from __future__ import annotations

import torch
import torch.nn as nn

from scripts.modeling.data.collators import _build_protein_batch, _pad_tokens, _stack_varlen
from scripts.modeling.data.sequence_utils import compute_folding_features, encode_dna_sequence
from scripts.xai.common import graph_to_protein_dict


class ScorerXLockMeanWrapper(nn.Module):
    """Expose mean x_lock [B, 33] as input while freezing graph topology and DNA."""

    output_key = "compat_logits"

    def __init__(self, scorer: nn.Module, ref_graph: dict, ref_sequence: str, device: torch.device):
        super().__init__()
        self.scorer = scorer
        self.device = device
        self.template = graph_to_protein_dict(ref_graph)
        self.num_nodes = int(self.template["x_lock"].shape[0])
        toks, lengths = _pad_tokens([encode_dna_sequence(ref_sequence)])
        folds = _stack_varlen([compute_folding_features(ref_sequence)])
        self.register_buffer("dna_tokens_1", toks.to(device), persistent=False)
        self.register_buffer("dna_lengths_1", lengths.to(device), persistent=False)
        self.register_buffer("dna_fold_1", folds.to(device), persistent=False)

    def forward(self, x_lock_mean_batch: torch.Tensor) -> torch.Tensor:
        graphs = []
        for x_lock_mean in x_lock_mean_batch:
            g = {k: v.clone() for k, v in self.template.items()}
            g["x_lock"] = x_lock_mean.unsqueeze(0).expand(self.num_nodes, -1)
            graphs.append(g)
        batch = _build_protein_batch(graphs)
        batch = {k: v.to(self.device) for k, v in batch.items()}
        bsz = x_lock_mean_batch.size(0)
        dna_tokens = self.dna_tokens_1.expand(bsz, -1)
        dna_lengths = self.dna_lengths_1.expand(bsz)
        dna_fold = self.dna_fold_1.expand(bsz, -1)
        out = self.scorer(batch, dna_tokens, dna_lengths, dna_fold, return_attn=False)
        return out[self.output_key].reshape(-1, 1)
