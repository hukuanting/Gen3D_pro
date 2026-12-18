from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import torch

from ..config.diffusion_config import DiffusionGeneratorTrainingConfig
from ..data.diffusion_generator_data import decode_diffusion_tokens, pad_raw_site_graphs
from ..models.diffusion_generator_model import SiteConditionedDiffusionGeneratorModel
from ..utils.checkpoint import load_checkpoint
from ..utils.generator_metrics import compute_specificity_scores
from .predictor import AptamerPredictor


class AptamerDiffusionGenerator:
    def __init__(
        self,
        checkpoint_path: str | Path,
        scorer_checkpoint_path: str | Path | None = None,
        device: str = "auto",
    ) -> None:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.ckpt_path = Path(checkpoint_path)
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"Diffusion generator checkpoint not found: {self.ckpt_path}")
        ckpt = load_checkpoint(self.ckpt_path, self.device)
        if not ckpt:
            raise ValueError(f"Failed to load diffusion generator checkpoint: {self.ckpt_path}")
        self.cfg = DiffusionGeneratorTrainingConfig.from_dict(ckpt.get("config", {}))
        self.model = SiteConditionedDiffusionGeneratorModel(self.cfg.diffusion).to(self.device)
        state = ckpt.get("diffusion_state_dict") or ckpt.get("model_state_dict") or ckpt.get("state_dict")
        if state is None:
            raise ValueError("Diffusion checkpoint does not contain a model state dict.")
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        self.model.eval()
        scorer_path = str(scorer_checkpoint_path or self.cfg.scorer_ckpt or "").strip()
        self.scorer = AptamerPredictor(scorer_path, device=device) if scorer_path else None
        print(f"[DiffusionGenerator] Loaded {self.ckpt_path.name} missing={len(missing)} unexpected={len(unexpected)}")

    @torch.no_grad()
    def _condition_from_graph(self, site_graph: dict) -> tuple[torch.Tensor | None, torch.Tensor | None, dict | None]:
        if self.scorer is not None and str(self.cfg.conditioning_mode) == "frozen_scorer":
            p_batch = self.scorer._prepare_protein(site_graph)
            site_emb, site_mask = self.scorer.model.protein_tower.encode_dense(
                x_lock=p_batch["x_lock"],
                x_esm=p_batch["x_esm"],
                pos=p_batch["pos"],
                edge_index=p_batch["edge_index"],
                edge_attr=p_batch["edge_attr"],
                batch=p_batch["batch"],
                max_nodes=int(self.cfg.diffusion.site_max_nodes),
            )
            return site_emb, site_mask, None
        raw_site = pad_raw_site_graphs([site_graph], max_nodes=int(self.cfg.diffusion.site_max_nodes))
        raw_site = {k: v.to(self.device) for k, v in raw_site.items()}
        return None, None, raw_site

    @torch.no_grad()
    def generate(
        self,
        site_graph: dict,
        num_candidates: int = 100,
        target_lengths: list[int] | None = None,
        temperature: float | None = None,
        guidance_scale: float | None = None,
        deduplicate: bool = True,
    ) -> List[str]:
        site_emb, site_mask, raw_site = self._condition_from_graph(site_graph)
        if target_lengths:
            lengths = [int(x) for x in target_lengths if int(x) > 0]
        else:
            min_len = max(1, int(self.cfg.min_seq_len))
            max_len = max(min_len, int(self.cfg.max_seq_len))
            step = 5
            lengths = list(range(min_len, max_len + 1, step))
        per_length = max(1, int(math.ceil(float(num_candidates) / float(max(1, len(lengths))))))
        out: list[str] = []
        seen = set()
        for length in lengths:
            length_tensor = torch.full((per_length,), int(length), dtype=torch.long, device=self.device)
            emb = site_emb
            mask = site_mask
            raw = raw_site
            if emb is not None and emb.size(0) == 1 and per_length > 1:
                emb = emb.expand(per_length, -1, -1)
            if mask is not None and mask.size(0) == 1 and per_length > 1:
                mask = mask.expand(per_length, -1)
            if raw is not None and per_length > 1:
                raw = {k: v.expand(per_length, *v.shape[1:]) for k, v in raw.items()}
            toks = self.model.sample(
                lengths=length_tensor,
                site_emb=emb,
                site_mask=mask,
                raw_site=raw,
                temperature=temperature,
                guidance_scale=guidance_scale,
                allow_n=False,
            )
            for row in toks:
                seq = decode_diffusion_tokens(row)
                if not seq:
                    continue
                if deduplicate and seq in seen:
                    continue
                seen.add(seq)
                out.append(seq)
                if len(out) >= int(num_candidates):
                    return out
        return out[: int(num_candidates)]

    def generate_and_rerank(
        self,
        site_graph: dict,
        matcher: AptamerPredictor,
        num_candidates: int = 512,
        top_k: int = 100,
        target_lengths: list[int] | None = None,
        off_target_graphs: list[dict] | None = None,
    ) -> List[Dict[str, float]]:
        candidates = self.generate(site_graph, num_candidates=num_candidates, target_lengths=target_lengths)
        rows = matcher.predict(site_graph, candidates)
        off_target_max = {str(seq): 0.0 for seq in candidates}
        for neg_graph in off_target_graphs or []:
            for row in matcher.predict(neg_graph, candidates):
                seq = str(row.get("sequence", ""))
                if seq:
                    off_target_max[seq] = max(off_target_max.get(seq, 0.0), float(row.get("compatibility_score", 0.0)))
        enriched: list[dict] = []
        for row in rows:
            spec = compute_specificity_scores(
                compatibility_score=float(row.get("compatibility_score", 0.0)),
                kd_proxy=float(row.get("kd_proxy", 0.0)),
                offtarget_max_compatibility=off_target_max.get(str(row.get("sequence", "")), 0.0),
            )
            merged = dict(row)
            merged.update(spec)
            enriched.append(merged)
        enriched.sort(key=lambda x: float(x.get("ranking_score", x.get("compatibility_score", 0.0))), reverse=True)
        return enriched[: int(top_k)]

