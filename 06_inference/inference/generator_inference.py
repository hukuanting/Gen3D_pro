from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import torch

from ..config.generator_config import DPOConfig, GeneratorFinetuneConfig, GeneratorPretrainConfig
from ..data.generator_data import (
    GENERATOR_VOCAB,
    clean_dna_sequence,
    decode_generator_tokens,
    encode_generator_sequence,
    seq_len_to_bin,
)
from ..interfaces.generator_interface import SiteConditionedGenerator
from ..models.generator_model import SiteConditionedGeneratorModel
from ..utils.checkpoint import load_checkpoint
from ..utils.generator_metrics import compute_specificity_scores
from .predictor import AptamerPredictor


def _infer_generator_config(cfg_dict: dict):
    if "generator_ckpt" in cfg_dict or "scorer_ckpt" in cfg_dict:
        return DPOConfig.from_dict(cfg_dict)
    if "site_encoder_ckpt" in cfg_dict or "feature_dir" in cfg_dict:
        return GeneratorFinetuneConfig.from_dict(cfg_dict)
    return GeneratorPretrainConfig.from_dict(cfg_dict)


class AptamerGenerator(SiteConditionedGenerator):
    """Site-conditioned sequence generator with optional scorer reranking."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        scorer_checkpoint_path: str | Path | None = None,
        device: str = "auto",
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.ckpt_path = Path(checkpoint_path)
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"Generator checkpoint not found: {self.ckpt_path}")

        ckpt = load_checkpoint(self.ckpt_path, self.device)
        if not ckpt:
            raise ValueError(f"Failed to load generator checkpoint: {self.ckpt_path}")

        cfg_dict = ckpt.get("config", {})
        self.cfg = _infer_generator_config(cfg_dict)
        self.model = SiteConditionedGeneratorModel(self.cfg.generator).to(self.device)

        state_dict = None
        for key in ("generator_state_dict", "model_state_dict", "state_dict"):
            if key in ckpt:
                state_dict = ckpt[key]
                break
        if state_dict is None and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            state_dict = ckpt
        if state_dict is None:
            raise ValueError("Generator checkpoint does not contain a recognizable state_dict payload.")

        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()
        self.scorer = AptamerPredictor(scorer_checkpoint_path, device=device) if scorer_checkpoint_path else None

        print(f"[Generator] Loaded checkpoint {self.ckpt_path.name}")
        print(f"  missing={len(missing)} unexpected={len(unexpected)}")

    @torch.no_grad()
    def generate(
        self,
        site_emb: torch.Tensor,
        num_candidates: int = 100,
        max_new_tokens: Optional[int] = None,
        target_len: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        site_mask: Optional[torch.Tensor] = None,
        length_bin: Optional[int] = None,
        deduplicate: bool = True,
    ) -> List[str]:
        """Generate aptamer candidates from a site embedding.

        XAI 對照實驗會指定 `target_len`，目的是讓三組條件使用相同長度
        conditioning；模型仍可提前產生 EOS，因此這裡不硬性裁切輸出序列。
        site_emb 的正式形狀為 [B, D] 或 [B, N_site, D]。
        """
        site_emb = site_emb.to(self.device)
        mask = site_mask.to(self.device) if site_mask is not None else None
        if target_len is not None:
            max_new_tokens = int(target_len)
            if length_bin is None:
                length_bin = seq_len_to_bin(int(target_len))
        lb = torch.tensor(length_bin, dtype=torch.long, device=self.device) if length_bin is not None else None

        tokens = self.model.generate(
            site_emb=site_emb,
            max_new_tokens=int(max_new_tokens or self.cfg.generator.max_seq_len),
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            num_return_sequences=max(1, int(num_candidates)),
            site_mask=mask,
            length_bin=lb,
        )
        seqs: List[str] = []
        seen = set()
        for row in tokens:
            seq = clean_dna_sequence(decode_generator_tokens(row))
            if not seq:
                continue
            if deduplicate:
                if seq in seen:
                    continue
                seen.add(seq)
            seqs.append(seq)
        return seqs

    @torch.no_grad()
    def encode_site(
        self,
        site_graph: dict,
        return_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Encode a protein-site graph into generator conditioning tokens.

        對應 spec 的 `site_emb = generator.encode_site(graph)`，但依目前專案
        W1 multi-token generator 架構回傳 batched tensor：

        - multi-token: site_emb [1, N_site_padded, H], site_mask [1, N_site_padded]
        - legacy pooled: site_emb [1, H], site_mask None

        這層封裝讓 XAI pipeline 不需要直接碰 scorer protein tower。
        """
        if self.scorer is None:
            raise RuntimeError("encode_site requires scorer_checkpoint_path when constructing AptamerGenerator.")

        p_batch = self.scorer._prepare_protein(site_graph)
        use_multi = getattr(self.cfg.generator, "use_multi_token_site", True)
        protein_tower = getattr(getattr(self.scorer, "model", None), "protein_tower", None)
        if use_multi and protein_tower is not None and hasattr(protein_tower, "encode_dense"):
            max_nodes = int(getattr(self.cfg.generator, "site_max_nodes", 128))
            site_emb, site_mask = protein_tower.encode_dense(
                x_lock=p_batch["x_lock"],
                x_esm=p_batch["x_esm"],
                pos=p_batch["pos"],
                edge_index=p_batch["edge_index"],
                edge_attr=p_batch["edge_attr"],
                batch=p_batch["batch"],
                max_nodes=max_nodes,
            )
        else:
            site_emb = self.scorer.model.encode_protein(p_batch)
            site_mask = None
        if return_mask:
            return site_emb, site_mask
        return site_emb

    @torch.no_grad()
    def teacher_forced_probs(
        self,
        site_emb: torch.Tensor,
        target_seq: str,
        site_mask: Optional[torch.Tensor] = None,
        length_bin: Optional[int] = None,
    ) -> torch.Tensor:
        """Teacher-force a known DNA sequence and return A/C/G/T probabilities.

        Input:
            site_emb: [1, H] 或 [1, N_site, H]；圖 2 ablation 會在 N_site
                維度將單一殘基 embedding zero-out。
            target_seq: ground-truth aptamer sequence。

        Output:
            Tensor [L_dna, 4]，欄位順序固定為 A, C, G, T。第 i 列表示
            P(base_i | BOS, base_1, ..., base_{i-1}, protein site)。
        """
        seq = clean_dna_sequence(target_seq)
        if not seq:
            return torch.zeros((0, 4), dtype=torch.float32, device=self.device)

        token_ids = encode_generator_sequence(seq, add_bos=True, add_eos=False)
        # teacher forcing 只取 DNA 位置，因此 input 長度為 L：BOS + 前 L-1 個 base。
        input_ids = token_ids[:-1] if len(token_ids) > 1 else [GENERATOR_VOCAB["<bos>"]]
        input_tokens = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        emb = site_emb.to(self.device)
        mask = site_mask.to(self.device) if site_mask is not None else None
        if length_bin is None:
            length_bin = seq_len_to_bin(len(seq))
        lb = torch.tensor([int(length_bin)], dtype=torch.long, device=self.device)

        logits = self.model(input_tokens, site_emb=emb, site_mask=mask, length_bin=lb)
        probs = torch.softmax(logits[0], dim=-1)
        base_ids = [
            GENERATOR_VOCAB["A"],
            GENERATOR_VOCAB["C"],
            GENERATOR_VOCAB["G"],
            GENERATOR_VOCAB["T"],
        ]
        return probs[:, base_ids]

    @torch.no_grad()
    def score_sequences(
        self,
        site_emb: torch.Tensor,
        sequences: List[str],
        site_mask: Optional[torch.Tensor] = None,
        length_bin: Optional[int] = None,
        batch_size: int = 128,
    ) -> List[Dict[str, float | int | str]]:
        """Score sequences with the generator's own conditional likelihood.

        This uses the same BOS -> DNA -> EOS autoregressive target convention as
        generator training and does not call the scorer/discriminator DNA tower.
        """
        clean = [clean_dna_sequence(seq) for seq in sequences]
        clean = [seq for seq in clean if seq and "N" not in seq]
        if not clean:
            return []

        emb = site_emb.to(self.device)
        if emb.ndim == 1:
            emb = emb.unsqueeze(0)
        mask = site_mask.to(self.device) if site_mask is not None else None
        rows: List[Dict[str, float | int | str]] = []
        pad_id = int(GENERATOR_VOCAB["<pad>"])

        for start in range(0, len(clean), max(1, int(batch_size))):
            chunk = clean[start : start + max(1, int(batch_size))]
            tokenized = [encode_generator_sequence(seq, add_bos=True, add_eos=True) for seq in chunk]
            input_lists = [toks[:-1] for toks in tokenized]
            target_lists = [toks[1:] for toks in tokenized]
            max_len = max(len(x) for x in input_lists)
            input_tokens = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=self.device)
            target_tokens = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=self.device)
            for idx, (inp, tgt) in enumerate(zip(input_lists, target_lists)):
                input_tokens[idx, : len(inp)] = torch.tensor(inp, dtype=torch.long, device=self.device)
                target_tokens[idx, : len(tgt)] = torch.tensor(tgt, dtype=torch.long, device=self.device)

            batch_emb = emb
            if batch_emb.size(0) == 1 and len(chunk) > 1:
                batch_emb = batch_emb.expand(len(chunk), *batch_emb.shape[1:])
            batch_mask = mask
            if batch_mask is not None and batch_mask.size(0) == 1 and len(chunk) > 1:
                batch_mask = batch_mask.expand(len(chunk), -1)

            lb = None
            if self.model.use_length_conditioning:
                if length_bin is not None:
                    bins = [int(length_bin)] * len(chunk)
                else:
                    bins = [seq_len_to_bin(len(seq)) for seq in chunk]
                lb = torch.tensor(bins, dtype=torch.long, device=self.device)

            total_log_prob = self.model.log_prob(
                input_tokens=input_tokens,
                target_tokens=target_tokens,
                site_emb=batch_emb,
                site_mask=batch_mask,
                length_bin=lb,
            )
            token_counts = target_tokens.ne(pad_id).sum(dim=1).clamp_min(1)
            mean_log_prob = total_log_prob / token_counts.to(total_log_prob.dtype)
            nll_per_token = -mean_log_prob
            perplexity = torch.exp(nll_per_token.clamp(max=50.0))
            for idx, seq in enumerate(chunk):
                rows.append(
                    {
                        "sequence": seq,
                        "generator_log_prob": float(total_log_prob[idx].detach().cpu().item()),
                        "generator_mean_log_prob": float(mean_log_prob[idx].detach().cpu().item()),
                        "generator_nll_per_token": float(nll_per_token[idx].detach().cpu().item()),
                        "generator_perplexity": float(perplexity[idx].detach().cpu().item()),
                        "generator_token_count": int(token_counts[idx].detach().cpu().item()),
                    }
                )
        return rows

    @torch.no_grad()
    def generate_diverse(
        self,
        site_emb: torch.Tensor,
        num_candidates: int = 100,
        temperatures: tuple[float, ...] = (0.85, 1.0, 1.15, 1.3, 1.45),
        top_ps: tuple[float, ...] = (0.92, 0.97, 1.0),
        top_ks: tuple[int, ...] = (0, 4, 8),
        site_mask: Optional[torch.Tensor] = None,
        length_bin: Optional[int] = None,
    ) -> List[str]:
        num_buckets = max(1, len(temperatures) * len(top_ps) * len(top_ks))
        per_bucket = max(1, int(math.ceil(float(num_candidates) / float(num_buckets))))
        out: List[str] = []
        seen = set()
        for temp in temperatures:
            for top_p in top_ps:
                for top_k in top_ks:
                    seqs = self.generate(
                        site_emb=site_emb,
                        num_candidates=per_bucket,
                        temperature=temp,
                        top_k=top_k,
                        top_p=top_p,
                        site_mask=site_mask,
                        length_bin=length_bin,
                    )
                    for seq in seqs:
                        if seq not in seen:
                            seen.add(seq)
                            out.append(seq)
        return out[: max(1, int(num_candidates))]

    @torch.no_grad()
    def generate_beam(
        self,
        site_emb: torch.Tensor,
        beam_width: int = 4,
        max_new_tokens: int | None = None,
        num_return_sequences: int = 1,
        site_mask: Optional[torch.Tensor] = None,
        length_bin: Optional[int] = None,
    ) -> List[str]:
        site_emb = site_emb.to(self.device)
        if site_emb.ndim == 1:
            site_emb = site_emb.unsqueeze(0)
        tokens = self.model.beam_search(
            site_emb=site_emb, # Note: SiteConditionedGeneratorModel.beam_search now supports batch dimension
            beam_width=beam_width,
            max_new_tokens=int(max_new_tokens or self.cfg.generator.max_seq_len),
            num_return_sequences=num_return_sequences,
            site_mask=site_mask.to(self.device) if site_mask is not None else None,
            length_bin=torch.tensor(length_bin, dtype=torch.long, device=self.device) if length_bin is not None else None,
        )
        seqs: List[str] = []
        seen = set()
        for row in tokens:
            seq = clean_dna_sequence(decode_generator_tokens(row))
            if seq and seq not in seen:
                seen.add(seq)
                seqs.append(seq)
        return seqs

    @torch.no_grad()
    def generate_with_constraints(
        self,
        site_emb: torch.Tensor,
        num_candidates: int = 100,
        target_length: int | None = None,
        required_motif: str | None = None,
        gc_range: tuple[float, float] | None = None,
        max_attempts_multiplier: int = 8,
        site_mask: Optional[torch.Tensor] = None,
    ) -> List[str]:
        accepted: List[str] = []
        seen = set()
        attempts = 0
        max_attempts = max(1, num_candidates * max_attempts_multiplier)
        motif = clean_dna_sequence(required_motif or "")
        length_bin = None
        if target_length is not None:
            from ..data.generator_data import seq_len_to_bin
            length_bin = seq_len_to_bin(target_length)
        
        while len(accepted) < num_candidates and attempts < max_attempts:
            attempts += 1
            seqs = self.generate_diverse(site_emb, num_candidates=min(16, num_candidates), site_mask=site_mask, length_bin=length_bin)
            for seq in seqs:
                if seq in seen:
                    continue
                seen.add(seq)
                if target_length is not None and len(seq) != int(target_length):
                    continue
                if motif and motif not in seq:
                    continue
                if gc_range is not None and seq:
                    gc = float(seq.count("G") + seq.count("C")) / float(len(seq))
                    if gc < float(gc_range[0]) or gc > float(gc_range[1]):
                        continue
                accepted.append(seq)
                if len(accepted) >= num_candidates:
                    break
        return accepted

    @torch.no_grad()
    def generate_from_site_graph(
        self,
        site_graph: dict,
        matcher: AptamerPredictor,
        num_candidates: int = 100,
        diverse: bool = True,
        target_lengths: Optional[List[int]] = None,
    ) -> List[str]:
        p_batch = matcher._prepare_protein(site_graph)
        use_multi = getattr(self.cfg.generator, "use_multi_token_site", True)
        protein_tower = getattr(getattr(matcher, "model", None), "protein_tower", None)
        if use_multi and protein_tower is not None and hasattr(protein_tower, "encode_dense"):
            max_nodes = getattr(self.cfg.generator, "site_max_nodes", 128)
            site_emb, site_mask = protein_tower.encode_dense(
                x_lock=p_batch["x_lock"],
                x_esm=p_batch["x_esm"],
                pos=p_batch["pos"],
                edge_index=p_batch["edge_index"],
                edge_attr=p_batch["edge_attr"],
                batch=p_batch["batch"],
                max_nodes=max_nodes,
            )
        else:
            site_emb = matcher.model.encode_protein(p_batch)
            site_mask = None

        if target_lengths:
            uniq_lengths = []
            seen_lengths = set()
            for value in target_lengths:
                try:
                    length = int(value)
                except Exception:
                    continue
                if length <= 0 or length in seen_lengths:
                    continue
                seen_lengths.add(length)
                uniq_lengths.append(length)
            if uniq_lengths:
                per_length = max(1, int(math.ceil(float(num_candidates) / float(len(uniq_lengths)))))
                seqs: List[str] = []
                seen = set()
                for target_length in uniq_lengths:
                    length_bin = seq_len_to_bin(target_length)
                    if diverse:
                        local = self.generate_diverse(
                            site_emb,
                            num_candidates=per_length,
                            site_mask=site_mask,
                            length_bin=length_bin,
                        )
                    else:
                        local = self.generate(
                            site_emb,
                            num_candidates=per_length,
                            site_mask=site_mask,
                            length_bin=length_bin,
                        )
                    for seq in local:
                        if seq not in seen:
                            seen.add(seq)
                            seqs.append(seq)
                if seqs:
                    return seqs[: max(1, int(num_candidates))]

        if diverse:
            return self.generate_diverse(site_emb, num_candidates=num_candidates, site_mask=site_mask)
        return self.generate(site_emb, num_candidates=num_candidates, site_mask=site_mask)

    def generate_and_rerank(
        self,
        site_graph: dict,
        matcher: AptamerPredictor,
        num_candidates: int = 1000,
        top_k: int = 100,
        off_target_graphs: Optional[List[dict]] = None,
        specificity_weight: float = 1.0,
        kd_weight: float = 0.0,
    ) -> List[Dict[str, float]]:
        candidates = self.generate_from_site_graph(site_graph, matcher, num_candidates=num_candidates, diverse=True)
        results = matcher.predict(site_graph, candidates)
        off_target_max = {str(seq): 0.0 for seq in candidates}
        for neg_graph in off_target_graphs or []:
            neg_rows = matcher.predict(neg_graph, candidates)
            for row in neg_rows:
                seq = str(row.get("sequence", ""))
                compat = float(row.get("compatibility_score", 0.0))
                if seq:
                    off_target_max[seq] = max(off_target_max.get(seq, 0.0), compat)
        enriched: List[Dict[str, float]] = []
        for row in results:
            spec = compute_specificity_scores(
                compatibility_score=float(row.get("compatibility_score", 0.0)),
                kd_proxy=float(row.get("kd_proxy", 0.0)),
                offtarget_max_compatibility=off_target_max.get(str(row.get("sequence", "")), 0.0),
                offtarget_weight=specificity_weight,
                kd_weight=kd_weight,
            )
            merged = dict(row)
            merged.update(spec)
            enriched.append(merged)
        sort_key = "ranking_score" if off_target_graphs else "compatibility_score"
        enriched.sort(key=lambda x: float(x.get(sort_key, 0.0)), reverse=True)
        return enriched[:top_k]


# Backward-compatible name used by the XAI task specification.
GeneratorInference = AptamerGenerator
