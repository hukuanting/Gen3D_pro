"""
loss_combiner.py
================
Multi-task loss aggregation for different training stages.
"""
from __future__ import annotations
import math
from typing import Dict, Any

import torch
import torch.nn as nn

from ..config.model_config import TrainingConfig
from .ranking_losses import margin_ranking_loss, in_batch_contrastive_loss
from .regression_losses import kd_regression_loss, structure_proxy_loss
from .sequence_losses import seq_map_contrastive_loss, nt_attention_supervision_loss
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..training.memory_bank import MemoryBank


def _current_seq_map_temp(cfg: TrainingConfig, epoch: int) -> float:
    t_max = cfg.seq_map_temp
    t_min = getattr(cfg, "seq_map_temp_min", 0.04)
    anneal = getattr(cfg, "temp_anneal_epochs", 30)
    if epoch >= anneal or anneal <= 0:
        return t_min
    progress = epoch / float(anneal)
    return t_max - (t_max - t_min) * (0.5 * (1.0 - math.cos(math.pi * progress)))


def resolve_seq_map_temp(cfg: TrainingConfig, epoch: int, override: float | torch.Tensor | None = None) -> float | torch.Tensor:
    """Return either the learnable override temperature or the scheduled scalar."""
    if override is not None:
        return override
    return _current_seq_map_temp(cfg, epoch)


def _build_positive_mask(seqs: list[str], recs: list[str], device: torch.device) -> torch.Tensor:
    bsz = len(seqs)
    mask = torch.eye(bsz, device=device)
    for i in range(bsz):
        for j in range(bsz):
            if i != j and seqs[i] == seqs[j] and recs[i] == recs[j] and recs[i] != "":
                mask[i, j] = 1.0
    return mask


def _embedding_norm_regularization(*embeddings: torch.Tensor, target_rms: float = 1.0) -> torch.Tensor:
    """Keep embedding RMS norms away from degenerate scale shortcuts."""
    penalties = []
    target = float(target_rms)
    for emb in embeddings:
        if emb is None or emb.numel() == 0:
            continue
        rms = emb.norm(dim=-1) / math.sqrt(max(1, emb.size(-1)))
        penalties.append((rms - target).pow(2).mean())
    if not penalties:
        device = embeddings[0].device if embeddings else "cpu"
        return torch.zeros((), device=device)
    return torch.stack(penalties).mean()


def _representation_distillation_loss(student: Dict[str, Any], teacher: Dict[str, Any] | None) -> torch.Tensor:
    """Keep finetune representations close to the pretrained initialization early on."""
    if teacher is None:
        return student["site_emb"].new_zeros(())
    return 0.5 * (
        (student["site_emb"] - teacher["site_emb"]).pow(2).mean()
        + (student["dna_emb"] - teacher["dna_emb"]).pow(2).mean()
    )


class PretrainLossCombiner:
    """Combines ranking, seq_map, structure, and NT losses for Pretrain."""
    def __init__(self, cfg: TrainingConfig):
        self.cfg = cfg
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def __call__(
        self,
        model_out_anchor: Dict[str, Any],
        model_out_neg: Dict[str, Any],
        batch: Dict[str, Any],
        epoch: int,
        memory_bank: MemoryBank | None,
        teacher_out_anchor: Dict[str, Any] | None = None,
        temp_override: float | torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        device = model_out_anchor["compat_logits"].device
        bsz = model_out_anchor["compat_logits"].size(0)

        loss_dict = {
            "loss": torch.zeros((), device=device),
            "pos": torch.zeros((), device=device),
            "pair": torch.zeros((), device=device),
            "kd": torch.zeros((), device=device),  # Always 0 for pretrain
            "struct": torch.zeros((), device=device),
            "seqm": torch.zeros((), device=device),
            "nt": torch.zeros((), device=device),
            "pair_acc": torch.zeros((), device=device),
            "inbatch": torch.zeros((), device=device),
            "embreg": torch.zeros((), device=device),
            "distill": torch.zeros((), device=device),
        }

        # 1. Base BCE
        pos_logit = model_out_anchor["compat_logits"]
        neg_logit = model_out_neg["compat_logits"]
        neg_bind_score = batch["neg_bind_score"].to(device, non_blocking=True)

        t_pos = torch.ones_like(pos_logit) * (1.0 - self.cfg.label_smoothing)
        pos_loss = self.bce(pos_logit, t_pos).mean()

        t_neg = torch.clamp(
            torch.zeros_like(neg_logit) + self.cfg.label_smoothing + self.cfg.neg_target_alpha * neg_bind_score,
            min=self.cfg.label_smoothing, max=self.cfg.neg_target_max
        )
        neg_loss = self.bce(neg_logit, t_neg).mean()

        # 2. Pair Ranking
        rank_loss, pair_acc = margin_ranking_loss(
            pos_logits=pos_logit,
            neg_logits=neg_logit,
            neg_bind_score=neg_bind_score,
            margin_start=self.cfg.margin_start,
            margin_end=self.cfg.margin_end,
            warm_epochs=self.cfg.margin_warm_epochs,
            current_epoch=epoch,
            adapt_hardness=self.cfg.margin_adapt_by_hardness,
            floor_ratio=self.cfg.margin_floor_ratio,
            loss_type=self.cfg.rank_loss,
        )

        pair_loss = pos_loss + neg_loss + self.cfg.lambda_rank * rank_loss
        loss_dict["pos"] = pos_loss.detach()
        loss_dict["pair"] = pair_loss.detach()
        loss_dict["pair_acc"] = pair_acc.detach()

        # 3. Seq-Map
        temp = resolve_seq_map_temp(self.cfg, epoch, temp_override)
        seqm_loss = seq_map_contrastive_loss(
            model_out_anchor["site_seq_proj"],
            model_out_anchor["dna_seq_proj"],
            temperature=temp,
            memory_bank=memory_bank,
            target_site_proj=(teacher_out_anchor["site_seq_proj"] if teacher_out_anchor is not None else None),
            target_dna_proj=(teacher_out_anchor["dna_seq_proj"] if teacher_out_anchor is not None else None),
        )
        loss_dict["seqm"] = seqm_loss.detach()

        # 4. Structure Proxy
        struct_loss = structure_proxy_loss(
            model_out_anchor["struct_pred"],
            batch["anchor_struct_proxy"].to(device, non_blocking=True),
            torch.ones(bsz, device=device)
        )
        loss_dict["struct"] = struct_loss.detach()

        # 5. NT Attention
        nt_loss = nt_attention_supervision_loss(
            model_out_anchor["nt_attn"],
            batch["anchor_nt_score"].to(device, non_blocking=True),
            batch["anchor_nt_mask"].to(device, non_blocking=True),
        )
        loss_dict["nt"] = nt_loss.detach()

        emb_reg = _embedding_norm_regularization(
            model_out_anchor["site_emb"],
            model_out_anchor["dna_emb"],
            model_out_neg["site_emb"],
            model_out_neg["dna_emb"],
            target_rms=self.cfg.embed_norm_target,
        )
        loss_dict["embreg"] = emb_reg.detach()
        loss_dict["distill"] = torch.zeros((), device=device)

        # Combine
        total = (
            pair_loss
            + self.cfg.lambda_seq_map * seqm_loss
            + self.cfg.lambda_struct * struct_loss
            + self.cfg.lambda_nt_attn * nt_loss
            + self.cfg.lambda_embed_norm * emb_reg
        )
        loss_dict["loss"] = total
        return loss_dict


class FinetuneStage1LossCombiner:
    """Combines Stage 1 losses: KD + struct + seq_map + nt (no pair ranking)."""
    def __init__(self, cfg: TrainingConfig, kd_mean: float, kd_std: float):
        self.cfg = cfg
        self.kd_mean = float(kd_mean)
        self.kd_std = float(max(1e-6, kd_std))
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def __call__(
        self,
        model_out: Dict[str, Any],
        batch: Dict[str, Any],
        epoch: int,
        memory_bank: MemoryBank | None,
        teacher_out: Dict[str, Any] | None = None,
        temp_override: float | torch.Tensor | None = None,
        transfer_teacher_out: Dict[str, Any] | None = None,
        rdrop_loss: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        device = model_out["compat_logits"].device

        loss_dict = {
            "loss": torch.zeros((), device=device),
            "pos": torch.zeros((), device=device),
            "pair": torch.zeros((), device=device),
            "kd": torch.zeros((), device=device),
            "struct": torch.zeros((), device=device),
            "seqm": torch.zeros((), device=device),
            "nt": torch.zeros((), device=device),
            "pair_acc": torch.zeros((), device=device),
            "inbatch": torch.zeros((), device=device),
            "embreg": torch.zeros((), device=device),
            "distill": torch.zeros((), device=device),
            "rdrop": torch.zeros((), device=device),
        }

        # 1. Base BCE
        pos_logit = model_out["compat_logits"]
        t_pos = torch.ones_like(pos_logit) * (1.0 - self.cfg.label_smoothing)
        pos_loss = self.bce(pos_logit, t_pos).mean()
        loss_dict["pos"] = pos_loss.detach()

        # 2. KD Regression
        kd_loss, _ = kd_regression_loss(
            model_out["kd_pred"],
            batch["kd_nm"].to(device, non_blocking=True),
            batch["has_kd_supervision"].to(device, non_blocking=True),
            self.kd_mean, self.kd_std,
        )
        loss_dict["kd"] = kd_loss.detach()

        # 3. Structure Proxy
        struct_loss = structure_proxy_loss(
            model_out["struct_pred"],
            batch["struct_proxy"].to(device, non_blocking=True),
            batch["structure_loss_weight"].to(device, non_blocking=True),
        )
        loss_dict["struct"] = struct_loss.detach()

        # 4. Seq-Map
        seq_mask = batch["enable_sequence_loss"].to(device, non_blocking=True)
        if bool((seq_mask > 0).any()):
            use = seq_mask > 0
            
            # Compute positive mask for multi-positive matches
            pos_mask = None
            if "seq_str" in batch and "record_ids" in batch:
                seqs = [batch["seq_str"][i] for i, u in enumerate(use) if u]
                recs = [batch["record_ids"][i] for i, u in enumerate(use) if u]
                pos_mask = _build_positive_mask(seqs, recs, device)
                
            seqm_loss = seq_map_contrastive_loss(
                model_out["site_seq_proj"][use],
                model_out["dna_seq_proj"][use],
                temperature=resolve_seq_map_temp(self.cfg, epoch, temp_override),
                memory_bank=memory_bank,
                target_site_proj=(teacher_out["site_seq_proj"][use] if teacher_out is not None else None),
                target_dna_proj=(teacher_out["dna_seq_proj"][use] if teacher_out is not None else None),
                positive_mask=pos_mask,
            )
        else:
            seqm_loss = torch.zeros((), device=device)
        loss_dict["seqm"] = seqm_loss.detach()

        # 5. NT Attention
        nt_sup_mask = batch["enable_nt_supervision"].to(device, non_blocking=True)
        if bool((nt_sup_mask > 0).any()):
            use_nt = nt_sup_mask > 0
            nt_loss = nt_attention_supervision_loss(
                model_out["nt_attn"][use_nt],
                batch["nt_score"].to(device, non_blocking=True)[use_nt],
                batch["nt_mask"].to(device, non_blocking=True)[use_nt],
            )
        else:
            nt_loss = torch.zeros((), device=device)
        loss_dict["nt"] = nt_loss.detach()

        emb_reg = _embedding_norm_regularization(
            model_out["site_emb"],
            model_out["dna_emb"],
            target_rms=self.cfg.embed_norm_target,
        )
        loss_dict["embreg"] = emb_reg.detach()
        distill_loss = _representation_distillation_loss(model_out, transfer_teacher_out)
        loss_dict["distill"] = distill_loss.detach()
        if rdrop_loss is None:
            rdrop_loss = torch.zeros((), device=device)
        loss_dict["rdrop"] = rdrop_loss.detach()

        total = (
            self.cfg.lambda_pos_bce * pos_loss
            + self.cfg.lambda_kd * kd_loss
            + self.cfg.lambda_struct * struct_loss
            + self.cfg.lambda_seq_map * seqm_loss
            + self.cfg.lambda_nt_attn * nt_loss
            + self.cfg.lambda_embed_norm * emb_reg
            + self.cfg.lambda_transfer_distill * distill_loss
            + self.cfg.lambda_rdrop * rdrop_loss
        )
        loss_dict["loss"] = total
        return loss_dict


class FinetuneStage2LossCombiner:
    """Combines Stage 2 losses: pair ranking + in-batch."""
    def __init__(self, cfg: TrainingConfig, type_weights: dict):
        self.cfg = cfg
        self.type_weights = type_weights
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def __call__(
        self,
        model_out_anchor: Dict[str, Any],
        model_out_neg: Dict[str, Any],
        batch: Dict[str, Any],
        epoch: int,
        head: nn.Module,
        transfer_teacher_out_anchor: Dict[str, Any] | None = None,
        transfer_teacher_out_neg: Dict[str, Any] | None = None,
    ) -> Dict[str, torch.Tensor]:
        device = model_out_anchor["compat_logits"].device

        loss_dict = {
            "loss": torch.zeros((), device=device),
            "pos": torch.zeros((), device=device),
            "pair": torch.zeros((), device=device),
            "kd": torch.zeros((), device=device),
            "struct": torch.zeros((), device=device),
            "seqm": torch.zeros((), device=device),
            "nt": torch.zeros((), device=device),
            "pair_acc": torch.zeros((), device=device),
            "inbatch": torch.zeros((), device=device),
            "embreg": torch.zeros((), device=device),
            "distill": torch.zeros((), device=device),
        }

        pos_logit = model_out_anchor["compat_logits"]
        neg_logit = model_out_neg["compat_logits"]
        neg_bind_score = batch["neg_bind_score"].to(device, non_blocking=True)

        w_list = [float(self.type_weights.get(t, 1.0)) for t in batch["hard_negative_type"]]
        pair_type_w = torch.tensor(w_list, dtype=torch.float32, device=device)

        pair_pos_loss = self.bce(pos_logit, torch.ones_like(pos_logit) * (1.0 - self.cfg.label_smoothing)).mean()
        neg_t = torch.clamp(
            torch.zeros_like(neg_logit) + self.cfg.label_smoothing + self.cfg.neg_target_alpha * neg_bind_score,
            min=self.cfg.label_smoothing,
            max=self.cfg.neg_target_max,
        )
        pair_neg_loss = self.bce(neg_logit, neg_t).mean()

        pair_rank_loss, pair_acc = margin_ranking_loss(
            pos_logits=pos_logit,
            neg_logits=neg_logit,
            neg_bind_score=neg_bind_score,
            margin_start=self.cfg.margin_start,
            margin_end=self.cfg.margin_end,
            warm_epochs=self.cfg.margin_warm_epochs,
            current_epoch=epoch,
            adapt_hardness=self.cfg.margin_adapt_by_hardness,
            floor_ratio=self.cfg.margin_floor_ratio,
            loss_type=self.cfg.rank_loss,
            sample_weight=pair_type_w,
        )

        pair_loss = pair_pos_loss + pair_neg_loss + self.cfg.lambda_rank * pair_rank_loss

        loss_dict["pair"] = pair_loss.detach()
        loss_dict["pair_acc"] = pair_acc.detach()

        pos_mask = None
        if "seq_str" in batch and "anchor_record_ids" in batch:
            pos_mask = _build_positive_mask(batch["seq_str"], batch["anchor_record_ids"], device)

        inbatch_loss = in_batch_contrastive_loss(
            model_out_anchor["site_emb"],
            model_out_anchor["dna_emb"],
            head,
            temperature=1.0,
            positive_mask=pos_mask,
        )
        loss_dict["inbatch"] = inbatch_loss.detach()

        emb_reg = _embedding_norm_regularization(
            model_out_anchor["site_emb"],
            model_out_anchor["dna_emb"],
            model_out_neg["site_emb"],
            model_out_neg["dna_emb"],
            target_rms=self.cfg.embed_norm_target,
        )
        loss_dict["embreg"] = emb_reg.detach()
        distill_loss = 0.5 * (
            _representation_distillation_loss(model_out_anchor, transfer_teacher_out_anchor)
            + _representation_distillation_loss(model_out_neg, transfer_teacher_out_neg)
        )
        loss_dict["distill"] = distill_loss.detach()

        total = (
            pair_loss
            + self.cfg.lambda_inbatch * inbatch_loss
            + self.cfg.lambda_embed_norm * emb_reg
            + self.cfg.lambda_transfer_distill * distill_loss
        )
        loss_dict["loss"] = total
        return loss_dict
