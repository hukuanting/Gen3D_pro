"""
generator_interface.py
======================
Abstract interface for Stage B: Site-Conditioned Generator.
Provided here purely to scaffold the future extension of this system.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Tuple

import torch

from ..inference.predictor import AptamerPredictor


class SiteConditionedGenerator(ABC):
    """
    Interface for a generative model that produces aptamer sequences
    conditioned on a protein site embedding.
    """

    @abstractmethod
    def generate(
        self,
        site_emb: torch.Tensor,
        num_candidates: int = 100,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> List[str]:
        """
        Generate candidate aptamer sequences for a given site embedding.

        Args:
            site_emb: [1, site_dim]
            num_candidates: number of sequences to generate

        Returns:
            List of generated DNA sequences.
        """
        pass

    @abstractmethod
    def generate_diverse(
        self,
        site_emb: torch.Tensor,
        num_candidates: int = 100,
        temperatures: Tuple[float, ...] = (0.7, 0.85, 1.0),
        top_ps: Tuple[float, ...] = (0.9, 0.95),
    ) -> List[str]:
        """Generate a more diverse candidate pool for a site embedding."""
        pass

    @abstractmethod
    def generate_with_constraints(
        self,
        site_emb: torch.Tensor,
        num_candidates: int = 100,
        target_length: Optional[int] = None,
        required_motif: Optional[str] = None,
        gc_range: Optional[Tuple[float, float]] = None,
    ) -> List[str]:
        """Generate candidates under simple sequence-level constraints."""
        pass

    @abstractmethod
    def generate_beam(
        self,
        site_emb: torch.Tensor,
        beam_width: int = 4,
        max_new_tokens: Optional[int] = None,
        num_return_sequences: int = 1,
    ) -> List[str]:
        """Generate top-likelihood sequences via beam search."""
        pass

    def generate_and_rerank(
        self,
        site_graph: dict,
        matcher: AptamerPredictor,
        num_candidates: int = 1000,
        top_k: int = 100,
        off_target_graphs: Optional[List[dict]] = None,
    ) -> List[Dict[str, float]]:
        """
        End-to-end pipeline:
        1. Site graph -> Protein Tower -> site_emb
        2. Generator(site_emb) -> candidates
        3. Matcher(site_graph, candidates) -> sorted results
        """
        # 1. Encode site
        p_batch = matcher._prepare_protein(site_graph)
        site_emb = matcher.model.encode_protein(p_batch)

        # 2. Generate candidates
        candidates = self.generate(site_emb, num_candidates)

        # 3. Score and rank
        results = matcher.predict(site_graph, candidates)
        results.sort(key=lambda x: x["compatibility_score"], reverse=True)

        return results[:top_k]
