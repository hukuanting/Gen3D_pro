from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import pandas as pd
from ..data.integrity import grouped_holdout, resolve_graph_paths, sequence_keys
import torch
import torch.nn.functional as F
from torch import amp
from torch.utils.data import DataLoader, random_split
from tqdm.auto import tqdm

from ..config.generator_config import DPOConfig, GeneratorFinetuneConfig, GeneratorPretrainConfig
from ..data.generator_data import (
    ConditionalGeneratorDataset,
    DNALanguageModelDataset,
    DPOPreferenceDataset,
    clean_dna_sequence,
    collate_generator_conditional,
    collate_generator_dpo,
    collate_generator_lm,
    decode_generator_tokens,
)
from ..losses.generator_losses import (
    autoregressive_nll_loss,
    conditional_generation_loss,
    dpo_loss,
    structural_regularization_loss,
)
from ..models.generator_model import SiteConditionedGeneratorModel
from ..models.dual_tower import DualTowerModel
from ..utils.checkpoint import load_checkpoint, restore_models
from ..utils.ema import EMATeacher
from ..utils.generator_metrics import compute_sequence_metrics, compute_specificity_scores, summarize_scorer_outputs
from ..utils.training_artifacts import save_training_plots, upsert_history_row, write_hparams_bundle
from .scheduler import get_lr_scheduler
from ..inference.predictor import AptamerPredictor
from ..inference.generator_inference import AptamerGenerator
from ..data.collators import _build_protein_batch
from ..utils.generator_metrics import is_valid_dna_sequence


def _build_conditional_generator_metadata(cfg: GeneratorFinetuneConfig, epoch: int | None = None) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    total_epochs = max(1, int(getattr(cfg, "epochs", 1) or 1))
    finetune_only_last_epochs = max(0, int(getattr(cfg, "finetune_only_last_epochs", 0) or 0))
    include_pretrain = bool(getattr(cfg, "include_pretrain_graphs", True))
    if epoch is not None and finetune_only_last_epochs > 0:
        include_pretrain = epoch <= max(0, total_epochs - finetune_only_last_epochs)

    finetune_meta_path = Path(cfg.metadata_path or str(Path(cfg.feature_dir) / "metadata.parquet"))
    if finetune_meta_path.exists():
        fin = pd.read_parquet(finetune_meta_path).copy()
        if bool(getattr(cfg, "exclude_blind_hotspots", True)) and "is_blind_hotspot" in fin.columns:
            fin = fin[fin["is_blind_hotspot"].fillna(0).astype(int).eq(0)].copy()
        if "enable_sequence_loss" in fin:
            fin = fin.loc[fin.enable_sequence_loss.eq(1)].copy()
        fin = resolve_graph_paths(fin, finetune_meta_path.parent)
        fin["source"] = "finetune"
        fin["source_weight"] = float(getattr(cfg, "finetune_source_weight", 1.0))
        frames.append(fin)

    if include_pretrain:
        pretrain_meta_path = Path(cfg.pretrain_metadata_path or str(Path(cfg.pretrain_feature_dir) / "metadata.parquet"))
        pretrain_graph_dir = Path(cfg.pretrain_feature_dir) / "graphs"
        if pretrain_meta_path.exists() and pretrain_graph_dir.exists():
            pre = pd.read_parquet(pretrain_meta_path).copy()
            if bool(getattr(cfg, "exclude_blind_hotspots", True)) and "is_blind_hotspot" in pre.columns:
                pre = pre[pre["is_blind_hotspot"].fillna(0).astype(int).eq(0)].copy()
            pre = pre[pre["dna_sequence"].astype(str).ne("")].copy()
            pre["aptamer_sequence_model"] = pre["dna_sequence"].astype(str)
            pre["graph_path"] = pre["sample_id"].astype(str).map(lambda s: str(pretrain_graph_dir / f"{s}.pt"))
            pre = pre[pre["graph_path"].map(lambda p: Path(str(p)).exists())].copy()
            pre["record_id"] = pre.get("record_id", pre["sample_id"].astype(str))
            pre["source"] = "pretrain"
            start_weight = float(getattr(cfg, "pretrain_source_weight", 0.35))
            final_weight = float(getattr(cfg, "pretrain_source_weight_final", start_weight))
            if epoch is None or total_epochs <= 1:
                current_weight = start_weight
            else:
                progress = float(max(0, epoch - 1)) / float(max(1, total_epochs - 1))
                current_weight = start_weight + (final_weight - start_weight) * progress
            pre["source_weight"] = current_weight
            keep_cols = [
                c for c in [
                    "record_id",
                    "sample_id",
                    "graph_path",
                    "aptamer_sequence_model",
                    "kd_nm",
                    "source",
                    "source_weight",
                    "is_blind_hotspot",
                    "site_id",
                ] if c in pre.columns
            ]
            pre = pre[keep_cols].copy()
            max_pre = int(getattr(cfg, "max_pretrain_rows", 0) or 0)
            if max_pre == 0 and len(frames) > 0:
                max_pre = len(frames[0]) * int(getattr(cfg, "pretrain_max_ratio", 4))
            if max_pre > 0 and len(pre) > max_pre:
                pre = pre.sample(n=max_pre, random_state=int(cfg.seed)).copy()
            frames.append(pre)

    if not frames:
        raise FileNotFoundError("No conditional generator metadata sources found.")

    merged = pd.concat(frames, ignore_index=True, sort=False)
    merged["source"] = merged["source"].fillna("unknown").astype(str)
    merged["source_weight"] = merged["source_weight"].fillna(1.0).astype(float)
    return merged


class _FrozenSiteEncoder(torch.nn.Module):
    def __init__(self, checkpoint_path: str | Path, device: torch.device):
        super().__init__()
        ckpt = load_checkpoint(checkpoint_path, device)
        cfg_dict = ckpt["config"]
        from ..config.model_config import FinetuneRunConfig, PretrainRunConfig

        if "training_stage" in cfg_dict or "feature_dir" in cfg_dict:
            cfg = FinetuneRunConfig.from_dict(cfg_dict)
        else:
            cfg = PretrainRunConfig.from_dict(cfg_dict)
        self.model = DualTowerModel(cfg.protein, cfg.dna, cfg.heads).to(device)
        restore_models(
            ckpt,
            protein_tower=self.model.protein_tower,
            dna_tower=self.model.dna_tower,
            compat_head=self.model.compat_head,
            kd_head=self.model.kd_head,
            struct_head=self.model.struct_head,
            seq_map_site_proj=self.model.seq_map_site_proj,
            seq_map_key_proj=self.model.seq_map_key_proj,
            strict=True,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode(self, graph_batch: dict) -> torch.Tensor:
        """Mean-pooled site embedding [B, H]. Used by legacy paths."""
        device = next(self.model.parameters()).device
        batch = {k: v.to(device) for k, v in graph_batch.items()}
        return self.model.encode_protein(batch)

    @torch.no_grad()
    def encode_dense(
        self,
        graph_batch: dict,
        max_nodes: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """W1: Per-node site embeddings [B, N_max, H] + mask [B, N_max].
        Returns dense node features for multi-token cross-attention conditioning.
        """
        device = next(self.model.parameters()).device
        batch = {k: v.to(device) for k, v in graph_batch.items()}
        return self.model.protein_tower.encode_dense(
            x_lock=batch["x_lock"],
            x_esm=batch["x_esm"],
            pos=batch["pos"],
            edge_index=batch["edge_index"],
            edge_attr=batch["edge_attr"],
            batch=batch["batch"],
            max_nodes=max_nodes,
        )


def _score_candidate_rows(
    site_graph: dict,
    candidates: list[str],
    scorer: AptamerPredictor,
    reward_mode: str,
    min_len: int,
    max_len: int,
    off_target_graphs: list[dict] | None = None,
    specificity_margin_weight: float = 1.0,
    specificity_kd_weight: float = 0.0,
) -> list[dict]:
    if not candidates:
        return []
    scored = scorer.predict(site_graph, candidates, batch_size=min(128, max(1, len(candidates))))
    off_target_max: dict[str, float] = {str(seq): 0.0 for seq in candidates}
    for neg_graph in off_target_graphs or []:
        neg_rows = scorer.predict(neg_graph, candidates, batch_size=min(128, max(1, len(candidates))))
        for neg_row in neg_rows:
            seq = str(neg_row.get("sequence", ""))
            compat = float(neg_row.get("compatibility_score", 0.0))
            if seq:
                off_target_max[seq] = max(off_target_max.get(seq, 0.0), compat)
    rows: list[dict] = []
    for row in scored:
        seq = str(row.get("sequence", ""))
        valid = is_valid_dna_sequence(seq, min_len=min_len, max_len=max_len, allow_n=False)
        gc = float(seq.count("G") + seq.count("C")) / float(len(seq)) if seq else 0.0
        gc_ok = bool(seq) and 0.25 <= gc <= 0.80
        compat = float(row.get("compatibility_score", 0.0))
        kd_proxy = float(row.get("kd_proxy", 0.0))
        spec = compute_specificity_scores(
            compatibility_score=compat,
            kd_proxy=kd_proxy,
            offtarget_max_compatibility=off_target_max.get(seq, 0.0),
            offtarget_weight=specificity_margin_weight,
            kd_weight=specificity_kd_weight,
        )
        reward = compat
        if reward_mode == "scorer_validity":
            if not valid:
                reward -= 10.0
            if valid and not gc_ok:
                reward -= 1.0
        elif reward_mode == "scorer_specificity":
            reward = float(spec["ranking_score"])
        elif reward_mode == "scorer_specificity_validity":
            reward = float(spec["ranking_score"])
            if not valid:
                reward -= 10.0
            if valid and not gc_ok:
                reward -= 1.0
        rows.append(
            {
                "sequence": seq,
                "compatibility_score": compat,
                "kd_proxy": kd_proxy,
                "offtarget_max_compatibility": float(spec["offtarget_max_compatibility"]),
                "specificity_margin": float(spec["specificity_margin"]),
                "ranking_score": float(spec["ranking_score"]),
                "valid": float(1.0 if valid else 0.0),
                "gc_ok": float(1.0 if gc_ok else 0.0),
                "reward": reward,
            }
        )
    rows.sort(
        key=lambda x: (x["reward"], x.get("specificity_margin", 0.0), x["compatibility_score"]),
        reverse=True,
    )
    return rows


def _build_offtarget_graph_lookup(feature_dir: Path) -> dict[str, list[str]]:
    lookup: dict[str, list[str]] = {}
    meta_lookup: dict[str, str] = {}

    def _register_graphs(df: pd.DataFrame) -> None:
        if df.empty or "sample_id" not in df.columns or "graph_path" not in df.columns:
            return
        subset = df[df["graph_path"].astype(str).ne("")].copy()
        for _, row in subset.iterrows():
            sample_id = str(row.get("sample_id", "") or "").strip()
            graph_path = str(row.get("graph_path", "") or "").strip()
            if sample_id and graph_path:
                meta_lookup[sample_id] = graph_path

    meta_path = feature_dir / "metadata.parquet"
    if meta_path.exists():
        _register_graphs(pd.read_parquet(meta_path))
    neg_meta_path = feature_dir / "negatives" / "negative_samples.parquet"
    if neg_meta_path.exists():
        _register_graphs(pd.read_parquet(neg_meta_path))

    pair_path = feature_dir / "negatives" / "hard_negative_pairs.parquet"
    if not pair_path.exists():
        return lookup
    pair_df = pd.read_parquet(pair_path)
    if pair_df.empty or "anchor_sample_id" not in pair_df.columns or "negative_sample_id" not in pair_df.columns:
        return lookup
    for _, row in pair_df.iterrows():
        anchor_id = str(row.get("anchor_sample_id", "") or "").strip()
        neg_id = str(row.get("negative_sample_id", "") or "").strip()
        graph_path = meta_lookup.get(neg_id, "")
        if not anchor_id or not graph_path:
            continue
        lookup.setdefault(anchor_id, [])
        if graph_path not in lookup[anchor_id]:
            lookup[anchor_id].append(graph_path)
    return lookup


def _resolve_offtarget_graphs_from_lookup(
    sample_id: str,
    offtarget_lookup: dict[str, list[str]],
    max_offtargets: int,
) -> list[dict]:
    if max_offtargets <= 0:
        return []
    graphs: list[dict] = []
    for graph_path in offtarget_lookup.get(str(sample_id or "").strip(), []):
        if not graph_path or not Path(graph_path).exists():
            continue
        graphs.append(torch.load(graph_path, map_location="cpu", weights_only=True))
        if len(graphs) >= max_offtargets:
            break
    return graphs


@torch.no_grad()
def build_dpo_preference_dataframe(
    cfg: DPOConfig,
    device: str = "cuda",
) -> pd.DataFrame:
    """Build reproducible DPO preference pairs from site graphs + generator + scorer.

    Output contract:
    - `site_emb`: list[float]
    - `winner_seq`, `loser_seq`
    - scorer statistics for auditing
    """
    feature_dir = Path(cfg.feature_dir)
    metadata_path = feature_dir / "metadata.parquet"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Feature metadata not found: {metadata_path}")
    if not str(cfg.generator_ckpt).strip():
        raise ValueError("DPOConfig.generator_ckpt is required to build preference data.")
    if not str(cfg.scorer_ckpt).strip():
        raise ValueError("DPOConfig.scorer_ckpt is required to build preference data.")

    meta = pd.read_parquet(metadata_path).copy()
    meta = meta[meta["graph_path"].astype(str).ne("")].copy()
    if int(cfg.max_sites_per_build) > 0:
        meta = meta.head(int(cfg.max_sites_per_build)).copy()

    generator = AptamerGenerator(cfg.generator_ckpt, scorer_checkpoint_path=None, device=device)
    scorer = AptamerPredictor(cfg.scorer_ckpt, device=device)
    site_encoder = _FrozenSiteEncoder(cfg.scorer_ckpt, scorer.device)
    offtarget_lookup = _build_offtarget_graph_lookup(feature_dir)
    max_nodes = int(getattr(cfg.generator, "site_max_nodes", 128))
    use_multi_token = bool(getattr(cfg.generator, "use_multi_token_site", True))

    rows: list[dict] = []
    for _, row in tqdm(meta.iterrows(), total=len(meta), desc="[DPO] Generating Preferences", dynamic_ncols=True):
        graph_path = Path(str(row["graph_path"]))
        if not graph_path.exists():
            continue
        site_graph = torch.load(str(graph_path), map_location="cpu", weights_only=True)
        off_target_graphs = _resolve_offtarget_graphs_from_lookup(
            sample_id=str(row.get("sample_id", "") or ""),
            offtarget_lookup=offtarget_lookup,
            max_offtargets=int(getattr(cfg, "specificity_max_offtargets", 0) or 0),
        )
        candidates = generator.generate_from_site_graph(
            site_graph=site_graph,
            matcher=scorer,
            num_candidates=int(cfg.num_candidates),
            diverse=True,
        )
        candidates = list(dict.fromkeys(str(s) for s in candidates if str(s)))
        scored = _score_candidate_rows(
            site_graph=site_graph,
            candidates=candidates,
            scorer=scorer,
            reward_mode=str(cfg.reward_mode),
            min_len=int(cfg.min_candidate_length),
            max_len=int(cfg.max_candidate_length),
            off_target_graphs=off_target_graphs,
            specificity_margin_weight=float(getattr(cfg, "specificity_margin_weight", 1.0)),
            specificity_kd_weight=float(getattr(cfg, "specificity_kd_weight", 0.0)),
        )
        if len(scored) < 2:
            continue

        n_top = max(1, int(round(len(scored) * float(cfg.top_fraction))))
        n_bottom = max(1, int(round(len(scored) * float(cfg.bottom_fraction))))
        winners = scored[:n_top]
        losers = scored[-n_bottom:]

        graph_batch = _build_protein_batch([site_graph])
        if use_multi_token:
            # W1: store dense per-node embeddings + shape
            dense_emb, node_mask = site_encoder.encode_dense(graph_batch, max_nodes=max_nodes)
            site_emb_flat = dense_emb[0].detach().cpu().tolist()   # list[list[float]] N×H
            site_mask_flat = node_mask[0].detach().cpu().tolist()   # list[bool] N
            site_emb_shape = [dense_emb.size(1), dense_emb.size(2)]  # [N_max, H]
        else:
            site_emb_vec = site_encoder.encode(graph_batch)[0].detach().cpu().tolist()
            site_emb_flat = site_emb_vec
            site_mask_flat = []
            site_emb_shape = [len(site_emb_vec)]

        for w in winners:
            for l in losers:
                if w["sequence"] == l["sequence"]:
                    continue
                rows.append(
                    {
                        "record_id": str(row.get("record_id", "")),
                        "sample_id": str(row.get("sample_id", "")),
                        "site_emb": site_emb_flat,
                        "site_mask": site_mask_flat,      # W1: per-node validity mask
                        "site_emb_shape": site_emb_shape, # W1: shape for reconstruction
                        "winner_seq": str(w["sequence"]),
                        "loser_seq": str(l["sequence"]),
                        "winner_reward": float(w["reward"]),
                        "loser_reward": float(l["reward"]),
                        "winner_compatibility_score": float(w["compatibility_score"]),
                        "loser_compatibility_score": float(l["compatibility_score"]),
                        "winner_kd_proxy": float(w["kd_proxy"]),
                        "loser_kd_proxy": float(l["kd_proxy"]),
                        "winner_offtarget_max_compatibility": float(w.get("offtarget_max_compatibility", 0.0)),
                        "loser_offtarget_max_compatibility": float(l.get("offtarget_max_compatibility", 0.0)),
                        "winner_specificity_margin": float(w.get("specificity_margin", 0.0)),
                        "loser_specificity_margin": float(l.get("specificity_margin", 0.0)),
                        "winner_ranking_score": float(w.get("ranking_score", w["reward"])),
                        "loser_ranking_score": float(l.get("ranking_score", l["reward"])),
                    }
                )

    return pd.DataFrame(rows)


def build_and_save_dpo_preferences(
    cfg: DPOConfig,
    device: str = "cuda",
    output_path: str | Path | None = None,
) -> Path:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(output_path) if output_path is not None else (out_dir / "preferences.parquet")
    df = build_dpo_preference_dataframe(cfg, device=device)
    df.to_parquet(out_path, index=False)
    summary = {
        "num_pairs": int(len(df)),
        "num_sites": int(df["sample_id"].nunique()) if len(df) and "sample_id" in df.columns else 0,
        "reward_mode": str(cfg.reward_mode),
        "generator_ckpt": str(cfg.generator_ckpt),
        "scorer_ckpt": str(cfg.scorer_ckpt),
    }
    (out_path.with_suffix(".summary.json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_path


class _BaseGeneratorTrainer:
    def __init__(self, device: str = "cuda"):
        self.device = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
        self.scaler = amp.GradScaler("cuda", enabled=(self.device.type == "cuda"))
        self.ema_model: Optional[EMATeacher] = None  # concrete trainers wire this up

    def _save_config(self, out_dir: Path, cfg: dict) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def _symmetric_rdrop_kl(self, logits_a: torch.Tensor, logits_b: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        log_p = F.log_softmax(logits_a, dim=-1)
        log_q = F.log_softmax(logits_b, dim=-1)
        kl_pq = F.kl_div(log_p, log_q, reduction="none", log_target=True).sum(dim=-1)
        kl_qp = F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(dim=-1)
        kl = 0.5 * (kl_pq + kl_qp)
        if pad_mask is not None:
            mask = pad_mask.to(dtype=kl.dtype, device=kl.device)
            return (kl * mask).sum() / mask.sum().clamp(min=1.0)
        return kl.mean()

    @staticmethod
    def _per_sequence_nll(
        logits: torch.Tensor,
        target_tokens: torch.Tensor,
        pad_token_id: int,
        label_smoothing: float,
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
        return (loss * token_mask).sum(dim=1) / token_mask.sum(dim=1).clamp(min=1.0)

    def _restore_checkpoint_if_needed(self, out_dir: Path) -> tuple[int, float, int]:
        start_epoch = 1
        best_val = float("inf")
        bad_epochs = 0
        ckpt_path = None
        if bool(getattr(self.cfg, "resume", False)):
            candidate = out_dir / "latest.pt"
            if candidate.exists():
                ckpt_path = candidate
        elif str(getattr(self.cfg, "init_ckpt", "") or "").strip():
            candidate = Path(str(getattr(self.cfg, "init_ckpt"))).expanduser()
            if candidate.exists():
                ckpt_path = candidate
        if ckpt_path is None:
            return start_epoch, best_val, bad_epochs

        ckpt = load_checkpoint(ckpt_path, self.device)
        if not ckpt:
            return start_epoch, best_val, bad_epochs
        state_dict = ckpt.get("generator_state_dict") or ckpt.get("model_state_dict") or ckpt.get("state_dict")
        if state_dict:
            self.model.load_state_dict(state_dict, strict=False)
        if bool(getattr(self.cfg, "resume", False)) and ckpt_path.name == "latest.pt":
            if "optimizer_state_dict" in ckpt:
                self.optim.load_state_dict(ckpt["optimizer_state_dict"])
            if self.scheduler is not None and "scheduler_state_dict" in ckpt:
                self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if self.scaler is not None and "scaler_state_dict" in ckpt:
                self.scaler.load_state_dict(ckpt["scaler_state_dict"])
            if self.ema_model is not None and "ema_state_dict" in ckpt:
                self.ema_model.load_state_dict(ckpt["ema_state_dict"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_val = float(ckpt.get("best_val", best_val))
            bad_epochs = int(ckpt.get("bad_epochs", 0))
        return start_epoch, best_val, bad_epochs

    def _optimizer_step(self) -> float:
        """Unscale → clip → step scaler → zero grad → step scheduler → update EMA.

        Returns the pre-clip gradient norm (useful for monitoring).
        Called once per gradient-accumulation window.
        """
        self.scaler.unscale_(self.optim)
        for p in self.model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                self.optim.zero_grad(set_to_none=True)
                self.scaler.update()
                return float("nan")
        total_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(getattr(self.cfg, "max_grad_norm", 1.0))))
        if not math.isfinite(total_norm):
            self.optim.zero_grad(set_to_none=True)
            self.scaler.update()
            return float("nan")
        self.scaler.step(self.optim)
        self.scaler.update()
        self.optim.zero_grad(set_to_none=True)
        if self.scheduler is not None:
            self.scheduler.step()
        if self.ema_model is not None:
            self.ema_model.update(self.model)
        return total_norm

    def _save_named_best_checkpoint(self, out_dir: Path, filename: str, payload: dict, val_metrics: dict) -> None:
        torch.save(payload, out_dir / filename)
        metrics_name = filename.replace(".pt", ".metrics.json")
        (out_dir / metrics_name).write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")

    @staticmethod
    def _conditional_selection_score(cfg: GeneratorFinetuneConfig, val_metrics: dict) -> float:
        mode = str(getattr(cfg, "selection_metric", "loss"))
        loss = float(val_metrics.get("loss", float("inf")))
        compat = float(val_metrics.get("scorer_compat_mean", 0.0))
        validity = float(val_metrics.get("seq_validity", 0.0))
        specificity = float(val_metrics.get("scorer_specificity_mean", 0.0))
        if mode == "loss":
            return loss
        if mode == "compat":
            return -compat
        if mode == "validity":
            return -validity
        if mode == "specificity":
            return -specificity
        return (
            float(getattr(cfg, "selection_weight_loss", 1.0)) * loss
            - float(getattr(cfg, "selection_weight_compat", 0.0)) * compat
            - float(getattr(cfg, "selection_weight_validity", 0.0)) * validity
            - float(getattr(cfg, "selection_weight_specificity", 0.0)) * specificity
        )

    def _should_early_stop(self, epoch: int, bad_epochs: int) -> bool:
        patience = int(getattr(self.cfg, "early_stop_patience", 0) or 0)
        start = int(getattr(self.cfg, "early_stop_start", 0) or 0)
        return patience > 0 and epoch >= start and bad_epochs >= patience

    def _split_dataset(self, dataset, val_ratio: float, seed: int):
        n_total = len(dataset)
        n_val = int(round(n_total * float(val_ratio)))
        n_val = max(1, min(n_total - 1, n_val)) if n_total > 1 else 0
        if n_val <= 0:
            return dataset, None
        n_train = n_total - n_val
        return random_split(
            dataset,
            [n_train, n_val],
            generator=torch.Generator().manual_seed(int(seed)),
        )

    def _build_scheduler(self, optimizer, num_batches: int, grad_accum_steps: int, epochs: int, warmup_ratio: float, min_lr_ratio: float):
        updates_per_epoch = max(1, math.ceil(max(1, num_batches) / max(1, grad_accum_steps)))
        total_steps = max(1, updates_per_epoch * max(1, epochs))
        warmup_steps = int(round(total_steps * float(warmup_ratio)))
        return get_lr_scheduler(
            optimizer,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            min_lr_ratio=min_lr_ratio,
        )

    def _save_checkpoint(self, out_dir: Path, epoch: int, model: SiteConditionedGeneratorModel, optimizer, scheduler, best_val: float, bad_epochs: int, val_metrics: dict):
        payload = {
            "epoch": int(epoch),
            "generator_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else {},
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else {},
            "scaler_state_dict": self.scaler.state_dict() if self.scaler is not None else {},
            "best_val": float(best_val),
            "bad_epochs": int(bad_epochs),
            "config": self.cfg.to_dict(),
            "val_metrics": val_metrics,
        }
        if self.ema_model is not None:
            payload["ema_state_dict"] = self.ema_model.state_dict()
        path = out_dir / "latest.pt"
        torch.save(payload, path)
        return payload

    def _save_best_checkpoint(self, out_dir: Path, payload: dict, val_metrics: dict) -> None:
        torch.save(payload, out_dir / "best.pt")
        (out_dir / "best_metrics.json").write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")
        # Save a standalone EMA checkpoint so inference can use it directly
        if self.ema_model is not None:
            ema_payload = {
                "generator_state_dict": self.ema_model.model.state_dict(),
                "config": payload.get("config", {}),
                "epoch": payload.get("epoch", 0),
            }
            torch.save(ema_payload, out_dir / "best_ema.pt")

    def _finalize_epoch(self, out_dir: Path, row: dict, plot_groups: list[tuple[str, str, list[str]]]):
        history = upsert_history_row(out_dir, row)
        save_training_plots(out_dir, history, plot_groups)
        return history


class DNALanguageModelTrainer(_BaseGeneratorTrainer):
    def __init__(self, cfg: GeneratorPretrainConfig, device: str = "cuda"):
        super().__init__(device=device)
        self.cfg = cfg
        self.model = SiteConditionedGeneratorModel(cfg.generator).to(self.device)
        self.optim = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scheduler = None
        if bool(getattr(cfg, "use_ema", True)):
            self.ema_model = EMATeacher(self.model, decay=float(getattr(cfg, "ema_decay", 0.999))).to(self.device)

    def build_loader(self) -> DataLoader:
        ds = DNALanguageModelDataset(
            pretrain_metadata_path=self.cfg.pretrain_metadata_path,
            finetune_metadata_path=self.cfg.finetune_metadata_path,
            raw_sequence_csv_paths=getattr(self.cfg, "raw_sequence_csv_paths", []),
            min_seq_len=self.cfg.min_seq_len,
            max_seq_len=self.cfg.max_seq_len,
            max_sequences=self.cfg.max_train_sequences,
            sequence_view=self.cfg.sequence_view,
            primer_trim_left=self.cfg.primer_trim_left,
            primer_trim_right=self.cfg.primer_trim_right,
            reverse_complement_prob=self.cfg.augment_reverse_complement_prob,
            substitution_prob=self.cfg.augment_substitution_prob,
            random_crop_prob=self.cfg.random_crop_prob,
            seed=self.cfg.seed,
        )
        return DataLoader(
            ds,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            collate_fn=collate_generator_lm,
        )

    def _step_loss(self, batch: dict) -> torch.Tensor:
        logits = self.model(batch["input_tokens"].to(self.device), site_emb=None)
        return autoregressive_nll_loss(
            logits,
            batch["target_tokens"].to(self.device),
            label_smoothing=self.cfg.label_smoothing,
        )

    def _run_loader(self, loader: DataLoader, train: bool, epoch: int) -> dict:
        self.model.train(mode=train)
        total_loss = 0.0
        total_tokens = 0
        grad_norm_sum = 0.0
        grad_norm_steps = 0
        skipped_steps = 0
        desc = f"{'Train' if train else 'Val'} LM E{epoch}"
        if train:
            self.optim.zero_grad(set_to_none=True)
        for step, batch in enumerate(tqdm(loader, desc=desc, disable=self.cfg.disable_tqdm, dynamic_ncols=True), start=1):
            with amp.autocast("cuda", enabled=(self.device.type == "cuda" and self.cfg.use_amp)):
                loss = self._step_loss(batch)
            if train and not torch.isfinite(loss):
                self.optim.zero_grad(set_to_none=True)
                skipped_steps += 1
                continue
            token_count = int(batch["target_tokens"].ne(self.cfg.generator.pad_token_id).sum().item())
            total_tokens += token_count
            total_loss += float(loss.detach()) * max(1, token_count)
            if train:
                scaled_loss = loss / max(1, self.cfg.grad_accum_steps)
                self.scaler.scale(scaled_loss).backward()
                if step % max(1, self.cfg.grad_accum_steps) == 0 or step == len(loader):
                    norm = self._optimizer_step()
                    if math.isfinite(norm):
                        grad_norm_sum += norm
                        grad_norm_steps += 1
                    else:
                        skipped_steps += 1
        avg_loss = total_loss / max(1, total_tokens)
        perplexity = float(math.exp(min(20.0, avg_loss)))
        avg_grad_norm = grad_norm_sum / max(1, grad_norm_steps)
        return {"loss": avg_loss, "perplexity": perplexity, "grad_norm": avg_grad_norm, "skipped_steps": skipped_steps}

    @torch.no_grad()
    def _validation_generation_metrics(self) -> dict:
        tokens = self.model.generate(
            site_emb=None,
            num_return_sequences=max(1, int(self.cfg.validation_num_generate)),
            max_new_tokens=min(int(self.cfg.generator.max_seq_len), int(self.cfg.max_seq_len)),
        )
        from ..data.generator_data import decode_generator_tokens, clean_dna_sequence

        seqs = [clean_dna_sequence(decode_generator_tokens(row)) for row in tokens]
        return compute_sequence_metrics(
            seqs,
            min_len=self.cfg.min_seq_len,
            max_len=self.cfg.max_seq_len,
            allow_n=False,
        )

    def run(self) -> None:
        out_dir = Path(self.cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self._save_config(out_dir, self.cfg.to_dict())
        write_hparams_bundle(out_dir, self.cfg.to_dict())

        full_ds = DNALanguageModelDataset(
            pretrain_metadata_path=self.cfg.pretrain_metadata_path,
            finetune_metadata_path=self.cfg.finetune_metadata_path,
            raw_sequence_csv_paths=getattr(self.cfg, "raw_sequence_csv_paths", []),
            min_seq_len=self.cfg.min_seq_len,
            max_seq_len=self.cfg.max_seq_len,
            max_sequences=self.cfg.max_train_sequences,
            sequence_view=self.cfg.sequence_view,
            primer_trim_left=self.cfg.primer_trim_left,
            primer_trim_right=self.cfg.primer_trim_right,
            reverse_complement_prob=self.cfg.augment_reverse_complement_prob,
            substitution_prob=self.cfg.augment_substitution_prob,
            random_crop_prob=self.cfg.random_crop_prob,
            seed=self.cfg.seed,
        )
        train_ds, val_ds = self._split_dataset(full_ds, 0.1, self.cfg.seed)
        train_loader = DataLoader(train_ds, batch_size=self.cfg.batch_size, shuffle=True, num_workers=self.cfg.num_workers, collate_fn=collate_generator_lm)
        val_loader = None if val_ds is None else DataLoader(val_ds, batch_size=self.cfg.batch_size, shuffle=False, num_workers=self.cfg.num_workers, collate_fn=collate_generator_lm)
        self.scheduler = self._build_scheduler(self.optim, len(train_loader), self.cfg.grad_accum_steps, self.cfg.epochs, self.cfg.warmup_ratio, self.cfg.min_lr_ratio)

        start_epoch, best_val, bad_epochs = self._restore_checkpoint_if_needed(out_dir)
        for epoch in range(start_epoch, int(self.cfg.epochs) + 1):
            train_m = self._run_loader(train_loader, train=True, epoch=epoch)
            val_m = train_m if val_loader is None else self._run_loader(val_loader, train=False, epoch=epoch)
            val_m.update(self._validation_generation_metrics())
            row = {
                "epoch": epoch,
                "train_loss": train_m["loss"],
                "val_loss": val_m["loss"],
                "train_perplexity": train_m["perplexity"],
                "val_perplexity": val_m["perplexity"],
                "seq_validity": val_m["seq_validity"],
                "seq_unique_frac": val_m["seq_unique_frac"],
                "seq_distinct_1": val_m["seq_distinct_1"],
                "seq_distinct_2": val_m["seq_distinct_2"],
                "grad_norm": float(train_m.get("grad_norm", 0.0)),
                "skipped_steps": int(train_m.get("skipped_steps", 0)),
                "lr": float(self.optim.param_groups[0]["lr"]),
            }
            payload = self._save_checkpoint(out_dir, epoch, self.model, self.optim, self.scheduler, best_val, bad_epochs, val_m)
            is_best = float(val_m["loss"]) < float(best_val)
            if is_best:
                best_val = float(val_m["loss"])
                bad_epochs = 0
                payload["best_val"] = best_val
                payload["bad_epochs"] = bad_epochs
                self._save_best_checkpoint(out_dir, payload, val_m)
            else:
                bad_epochs += 1
            self._finalize_epoch(
                out_dir,
                row,
                [
                    ("loss_curve.png", "Generator LM Loss", ["train_loss", "val_loss"]),
                    ("perplexity_curve.png", "Generator LM Perplexity", ["train_perplexity", "val_perplexity"]),
                    ("sequence_curve.png", "Generator LM Sequence Metrics", ["seq_validity", "seq_unique_frac", "seq_distinct_1", "seq_distinct_2"]),
                    ("grad_norm_curve.png", "Generator LM Gradient Norm", ["grad_norm"]),
                    ("skip_curve.png", "Generator LM Skipped Steps", ["skipped_steps"]),
                    ("lr_curve.png", "Generator LM LR", ["lr"]),
                ],
            )
            if self._should_early_stop(epoch, bad_epochs):
                print(f"[GeneratorLM] Early stopping triggered at epoch {epoch}.")
                break


class ConditionalGeneratorTrainer(_BaseGeneratorTrainer):
    def __init__(self, cfg: GeneratorFinetuneConfig, device: str = "cuda"):
        super().__init__(device=device)
        self.cfg = cfg
        self.model = SiteConditionedGeneratorModel(cfg.generator).to(self.device)
        self.site_encoder = _FrozenSiteEncoder(cfg.site_encoder_ckpt, self.device)
        self.optim = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scheduler = None
        self.scorer = AptamerPredictor(cfg.scorer_ckpt, device=device) if str(cfg.scorer_ckpt).strip() else None
        self.offtarget_graph_lookup = _build_offtarget_graph_lookup(Path(cfg.feature_dir))
        if bool(getattr(cfg, "use_ema", True)):
            self.ema_model = EMATeacher(self.model, decay=float(getattr(cfg, "ema_decay", 0.999))).to(self.device)

    @staticmethod
    def _validation_offtarget_graphs(
        graphs: list[dict],
        parent_record_ids: list[str],
        dna_chain_ids: list[str],
        idx: int,
    ) -> list[dict]:
        target_parent = str(parent_record_ids[idx] or "")
        target_chain = str(dna_chain_ids[idx] or "")
        fallback: list[dict] = []
        for j, graph in enumerate(graphs):
            if j == idx:
                continue
            other_parent = str(parent_record_ids[j] or "")
            other_chain = str(dna_chain_ids[j] or "")
            if target_parent and other_parent == target_parent and target_chain and other_chain and other_chain != target_chain:
                fallback.append(graph)
        return fallback[: min(4, len(fallback))]

    def _specificity_regularizer_weights(
        self,
        pred_tokens: torch.Tensor,
        batch: dict,
    ) -> torch.Tensor:
        graphs = batch.get("graphs", [])
        sample_ids = [str(x or "") for x in batch.get("sample_id", [""] * len(graphs))]
        parent_record_ids = [str(x or "") for x in batch.get("parent_record_id", [""] * len(graphs))]
        dna_chain_ids = [str(x or "") for x in batch.get("dna_chain_id", [""] * len(graphs))]
        max_offtargets = int(getattr(self.cfg, "specificity_reg_max_offtargets", 4) or 0)
        weights: list[float] = []
        seqs = [clean_dna_sequence(decode_generator_tokens(row)) for row in pred_tokens]
        for idx, (graph, seq) in enumerate(zip(graphs, seqs)):
            if not seq:
                weights.append(2.0)
                continue
            target_rows = self.scorer.predict(graph, [seq], batch_size=1)
            target_compat = float(target_rows[0].get("compatibility_score", 0.0)) if target_rows else 0.0
            off_target_graphs = _resolve_offtarget_graphs_from_lookup(
                sample_id=sample_ids[idx],
                offtarget_lookup=self.offtarget_graph_lookup,
                max_offtargets=max_offtargets,
            )
            if not off_target_graphs:
                off_target_graphs = self._validation_offtarget_graphs(graphs, parent_record_ids, dna_chain_ids, idx)
            off_target_max = 0.0
            for neg_graph in off_target_graphs[:max_offtargets]:
                neg_rows = self.scorer.predict(neg_graph, [seq], batch_size=1)
                if neg_rows:
                    off_target_max = max(off_target_max, float(neg_rows[0].get("compatibility_score", 0.0)))
            penalty = max(0.0, off_target_max - target_compat)
            weights.append(1.0 + penalty)
        return torch.tensor(weights, dtype=torch.float32, device=self.device)

    def build_loader(self) -> DataLoader:
        meta = _build_conditional_generator_metadata(self.cfg)
        ds = ConditionalGeneratorDataset(
            meta,
            sequence_view=self.cfg.sequence_view,
            primer_trim_left=self.cfg.primer_trim_left,
            primer_trim_right=self.cfg.primer_trim_right,
            reverse_complement_prob=(self.cfg.augment_reverse_complement_prob if self.cfg.augment else 0.0),
            substitution_prob=(self.cfg.augment_substitution_prob if self.cfg.augment else 0.0),
            random_crop_prob=(self.cfg.augment_random_crop_prob if self.cfg.augment else 0.0),
            kd_weight_power=float(getattr(self.cfg, "kd_weight_power", 0.0)),
            seed=self.cfg.seed,
        )
        return DataLoader(
            ds,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            collate_fn=collate_generator_conditional,
        )

    def training_step(self, batch: dict) -> torch.Tensor:
        # W1: use multi-token site encoding (dense per-node embeddings)
        max_nodes = int(getattr(self.cfg.generator, "site_max_nodes", 128))
        use_multi = bool(getattr(self.cfg.generator, "use_multi_token_site", True))
        if use_multi:
            site_emb, site_mask = self.site_encoder.encode_dense(
                batch["graph"], max_nodes=max_nodes
            )
        else:
            site_emb = self.site_encoder.encode(batch["graph"])
            site_mask = None

        # W5: length conditioning
        length_bin = batch.get("length_bin", None)
        if length_bin is not None:
            length_bin = length_bin.to(self.device)

        logits = self.model(
            batch["input_tokens"].to(self.device),
            site_emb=site_emb,
            site_mask=site_mask if use_multi else None,
            length_bin=length_bin,
        )
        target_tokens = batch["target_tokens"].to(self.device)
        sample_weight = batch["sample_weight"].to(self.device)
        per_seq_loss = self._per_sequence_nll(
            logits,
            target_tokens,
            pad_token_id=self.cfg.generator.pad_token_id,
            label_smoothing=self.cfg.label_smoothing,
        )
        if float(getattr(self.cfg, "lambda_specificity_reg", 0.0)) > 0 and self.scorer is not None:
            spec_weights = self._specificity_regularizer_weights(logits.detach().argmax(dim=-1), batch)
            sample_weight = sample_weight * (1.0 + float(getattr(self.cfg, "lambda_specificity_reg", 0.0)) * (spec_weights - 1.0))
        loss = (per_seq_loss * sample_weight).mean()
        if self.cfg.lambda_struct_reg > 0:
            loss = loss + float(self.cfg.lambda_struct_reg) * structural_regularization_loss(logits, target_tokens)
        if self.cfg.lambda_rdrop > 0:
            logits_2 = self.model(
                batch["input_tokens"].to(self.device),
                site_emb=site_emb,
                site_mask=site_mask if use_multi else None,
                length_bin=length_bin,
            )
            rdrop = self._symmetric_rdrop_kl(
                logits,
                logits_2,
                pad_mask=batch["target_tokens"].to(self.device).ne(self.cfg.generator.pad_token_id),
            )
            loss = loss + float(self.cfg.lambda_rdrop) * rdrop
        return loss

    def _run_loader(self, loader: DataLoader, train: bool, epoch: int) -> dict:
        self.model.train(mode=train)
        total_loss = 0.0
        total_batches = 0
        grad_norm_sum = 0.0
        grad_norm_steps = 0
        skipped_steps = 0
        desc = f"{'Train' if train else 'Val'} GEN E{epoch}"
        if train:
            self.optim.zero_grad(set_to_none=True)
        for step, batch in enumerate(tqdm(loader, desc=desc, disable=self.cfg.disable_tqdm, dynamic_ncols=True), start=1):
            with amp.autocast("cuda", enabled=(self.device.type == "cuda" and self.cfg.use_amp)):
                loss = self.training_step(batch)
            if train and not torch.isfinite(loss):
                self.optim.zero_grad(set_to_none=True)
                skipped_steps += 1
                continue
            total_loss += float(loss.detach())
            total_batches += 1
            if train:
                scaled_loss = loss / max(1, self.cfg.grad_accum_steps)
                self.scaler.scale(scaled_loss).backward()
                if step % max(1, self.cfg.grad_accum_steps) == 0 or step == len(loader):
                    norm = self._optimizer_step()
                    if math.isfinite(norm):
                        grad_norm_sum += norm
                        grad_norm_steps += 1
                    else:
                        skipped_steps += 1
        avg_loss = total_loss / max(1, total_batches)
        perplexity = float(math.exp(min(20.0, avg_loss)))
        avg_grad_norm = grad_norm_sum / max(1, grad_norm_steps)
        return {"loss": avg_loss, "perplexity": perplexity, "grad_norm": avg_grad_norm, "skipped_steps": skipped_steps}

    @torch.no_grad()
    def _validation_generation_metrics(self, loader: DataLoader | None) -> dict:
        if loader is None:
            return compute_sequence_metrics(
                [],
                min_len=max(1, int(getattr(self.cfg, "min_seq_len", 15))),
                max_len=min(
                    int(self.cfg.generator.max_seq_len),
                    int(getattr(self.cfg, "max_seq_len", self.cfg.generator.max_seq_len)),
                ),
                allow_n=False,
            )
        from ..data.generator_data import decode_generator_tokens, clean_dna_sequence

        generated: list[str] = []
        scorer_rows: list[dict] = []
        specificity_rows: list[dict] = []
        remaining = max(1, int(self.cfg.validation_max_sites))
        max_nodes = int(getattr(self.cfg.generator, "site_max_nodes", 128))
        use_multi = bool(getattr(self.cfg.generator, "use_multi_token_site", True))
        for batch in loader:
            if remaining <= 0:
                break
            graphs = batch.get("graphs", [])
            sample_ids = [str(x or "") for x in batch.get("sample_id", [""] * len(graphs))]
            parent_record_ids = [str(x or "") for x in batch.get("parent_record_id", [""] * len(graphs))]
            dna_chain_ids = [str(x or "") for x in batch.get("dna_chain_id", [""] * len(graphs))]
            use_count = min(len(graphs), remaining)
            if use_count <= 0:
                continue
            graph_batch = _build_protein_batch(graphs[:use_count])
            if use_multi:
                site_emb, site_mask = self.site_encoder.encode_dense(graph_batch, max_nodes=max_nodes)
                site_emb = site_emb[:use_count]
                site_mask = site_mask[:use_count]
            else:
                site_emb = self.site_encoder.encode(graph_batch)
                site_mask = None
            length_bin = batch.get("length_bin")
            if length_bin is not None:
                length_bin = None  # Force unconditional generation to avoid leaking targets
            toks = self.model.generate(
                site_emb=site_emb,
                site_mask=site_mask if use_multi else None,
                length_bin=length_bin,
                num_return_sequences=1,
                max_new_tokens=self.cfg.generator.max_seq_len,
            )
            seqs = [clean_dna_sequence(decode_generator_tokens(row)) for row in toks]
            generated.extend(seqs)
            if self.scorer is not None:
                for idx, (graph, seq) in enumerate(zip(graphs[:use_count], seqs)):
                    if not seq:
                        continue
                    scored = self.scorer.predict(graph, [seq], batch_size=1)
                    scorer_rows.extend(scored)
                    target_row = scored[0] if scored else {"compatibility_score": 0.0, "kd_proxy": 0.0}
                    off_target_graphs = _resolve_offtarget_graphs_from_lookup(
                        sample_id=sample_ids[idx],
                        offtarget_lookup=self.offtarget_graph_lookup,
                        max_offtargets=4,
                    )
                    if not off_target_graphs:
                        off_target_graphs = self._validation_offtarget_graphs(
                            graphs[:use_count],
                            parent_record_ids[:use_count],
                            dna_chain_ids[:use_count],
                            idx,
                        )
                    off_target_max = 0.0
                    for neg_graph in off_target_graphs:
                        neg_rows = self.scorer.predict(neg_graph, [seq], batch_size=1)
                        if neg_rows:
                            off_target_max = max(off_target_max, float(neg_rows[0].get("compatibility_score", 0.0)))
                    specificity_rows.append(
                        compute_specificity_scores(
                            compatibility_score=float(target_row.get("compatibility_score", 0.0)),
                            kd_proxy=float(target_row.get("kd_proxy", 0.0)),
                            offtarget_max_compatibility=off_target_max,
                        )
                    )
            remaining -= use_count
        metrics = compute_sequence_metrics(
            generated,
            min_len=max(1, int(getattr(self.cfg, "min_seq_len", 15))),
            max_len=min(
                int(self.cfg.generator.max_seq_len),
                int(getattr(self.cfg, "max_seq_len", self.cfg.generator.max_seq_len)),
            ),
            allow_n=False,
        )
        if self.scorer is not None:
            metrics.update(summarize_scorer_outputs(scorer_rows))
            if specificity_rows:
                margins = [float(r.get("specificity_margin", 0.0)) for r in specificity_rows]
                rankings = [float(r.get("ranking_score", 0.0)) for r in specificity_rows]
                off_max = [float(r.get("offtarget_max_compatibility", 0.0)) for r in specificity_rows]
                metrics.update(
                    {
                        "scorer_specificity_mean": float(sum(margins)) / float(len(margins)),
                        "scorer_specificity_median": float(sorted(margins)[len(margins) // 2]),
                        "scorer_ranking_mean": float(sum(rankings)) / float(len(rankings)),
                        "scorer_offtarget_compat_mean": float(sum(off_max)) / float(len(off_max)),
                    }
                )
        return metrics

    def run(self) -> None:
        out_dir = Path(self.cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self._save_config(out_dir, self.cfg.to_dict())
        write_hparams_bundle(out_dir, self.cfg.to_dict())

        # Build a stable finetune-only validation split so our conditional metrics are comparable across epochs.
        finetune_only_cfg = GeneratorFinetuneConfig.from_dict({**self.cfg.to_dict(), "include_pretrain_graphs": False})
        fin = _build_conditional_generator_metadata(finetune_only_cfg)
        if len(fin) < 2:
            raise RuntimeError("ConditionalGenerator requires at least 2 finetune rows to build a train/val split.")
        fin_train, fin_val = grouped_holdout(fin, int(self.cfg.seed))

        # Train dataset: finetune-train + optional pretrain graph rows (never included in validation).
        train_meta = fin_train
        if bool(getattr(self.cfg, "include_pretrain_graphs", True)):
            pre_cfg = GeneratorFinetuneConfig.from_dict({**self.cfg.to_dict(), "include_pretrain_graphs": True})
            pre_all = _build_conditional_generator_metadata(pre_cfg)
            pre_all = pre_all[pre_all["source"].astype(str).eq("pretrain")].copy()
            pre_all = pre_all.loc[~sequence_keys(pre_all).isin(sequence_keys(fin_val))]
            if len(pre_all):
                train_meta = pd.concat([train_meta, pre_all], ignore_index=True, sort=False)

        train_ds_mixed = ConditionalGeneratorDataset(
            train_meta,
            sequence_view=self.cfg.sequence_view,
            primer_trim_left=self.cfg.primer_trim_left,
            primer_trim_right=self.cfg.primer_trim_right,
            reverse_complement_prob=(self.cfg.augment_reverse_complement_prob if self.cfg.augment else 0.0),
            substitution_prob=(self.cfg.augment_substitution_prob if self.cfg.augment else 0.0),
            random_crop_prob=(self.cfg.augment_random_crop_prob if self.cfg.augment else 0.0),
            kd_weight_power=float(getattr(self.cfg, "kd_weight_power", 0.0)),
            seed=self.cfg.seed,
        )
        train_ds_finetune = ConditionalGeneratorDataset(
            fin_train,
            sequence_view=self.cfg.sequence_view,
            primer_trim_left=self.cfg.primer_trim_left,
            primer_trim_right=self.cfg.primer_trim_right,
            reverse_complement_prob=(self.cfg.augment_reverse_complement_prob if self.cfg.augment else 0.0),
            substitution_prob=(self.cfg.augment_substitution_prob if self.cfg.augment else 0.0),
            random_crop_prob=(self.cfg.augment_random_crop_prob if self.cfg.augment else 0.0),
            kd_weight_power=float(getattr(self.cfg, "kd_weight_power", 0.0)),
            seed=self.cfg.seed,
        )
        val_ds = ConditionalGeneratorDataset(
            fin_val,
            sequence_view=self.cfg.sequence_view,
            primer_trim_left=self.cfg.primer_trim_left,
            primer_trim_right=self.cfg.primer_trim_right,
            reverse_complement_prob=0.0,
            substitution_prob=0.0,
            random_crop_prob=0.0,
            kd_weight_power=0.0,
            seed=self.cfg.seed,
        )
        train_loader_mixed = DataLoader(
            train_ds_mixed,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            collate_fn=collate_generator_conditional,
        )
        train_loader_finetune = DataLoader(
            train_ds_finetune,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            collate_fn=collate_generator_conditional,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            collate_fn=collate_generator_conditional,
        )

        self.scheduler = self._build_scheduler(
            self.optim,
            num_batches=max(len(train_loader_mixed), len(train_loader_finetune)),
            grad_accum_steps=self.cfg.grad_accum_steps,
            epochs=self.cfg.epochs,
            warmup_ratio=self.cfg.warmup_ratio,
            min_lr_ratio=self.cfg.min_lr_ratio,
        )

        start_epoch, best_val, bad_epochs = self._restore_checkpoint_if_needed(out_dir)
        best_loss = float("inf")
        best_compat = float("-inf")
        best_validity = float("-inf")
        for epoch in range(start_epoch, int(self.cfg.epochs) + 1):
            total_epochs = max(1, int(self.cfg.epochs))
            finetune_only_last = max(0, int(getattr(self.cfg, "finetune_only_last_epochs", 0) or 0))
            finetune_only = finetune_only_last > 0 and epoch > (total_epochs - finetune_only_last)

            # Anneal the pretrain contribution over time by mutating the in-memory training metadata.
            if not finetune_only:
                start_w = float(getattr(self.cfg, "pretrain_source_weight", 0.35))
                final_w = float(getattr(self.cfg, "pretrain_source_weight_final", start_w))
                progress = float(max(0, epoch - 1)) / float(max(1, total_epochs - 1))
                current_w = start_w + (final_w - start_w) * progress
                if "source" in train_ds_mixed.df.columns and "source_weight" in train_ds_mixed.df.columns:
                    m = train_ds_mixed.df["source"].astype(str).eq("pretrain")
                    if m.any():
                        train_ds_mixed.df.loc[m, "source_weight"] = float(current_w)
                train_loader = train_loader_mixed
            else:
                train_loader = train_loader_finetune
            train_m = self._run_loader(train_loader, train=True, epoch=epoch)
            val_m = train_m if val_loader is None else self._run_loader(val_loader, train=False, epoch=epoch)
            val_m.update(self._validation_generation_metrics(val_loader))
            row = {
                "epoch": epoch,
                "train_loss": train_m["loss"],
                "val_loss": val_m["loss"],
                "train_perplexity": train_m["perplexity"],
                "val_perplexity": val_m["perplexity"],
                "seq_validity": val_m["seq_validity"],
                "seq_unique_frac": val_m["seq_unique_frac"],
                "seq_distinct_1": val_m["seq_distinct_1"],
                "seq_distinct_2": val_m["seq_distinct_2"],
                "scorer_compat_mean": float(val_m.get("scorer_compat_mean", 0.0)),
                "scorer_kd_mean": float(val_m.get("scorer_kd_mean", 0.0)),
                "grad_norm": float(train_m.get("grad_norm", 0.0)),
                "skipped_steps": int(train_m.get("skipped_steps", 0)),
                "lr": float(self.optim.param_groups[0]["lr"]),
            }
            payload = self._save_checkpoint(out_dir, epoch, self.model, self.optim, self.scheduler, best_val, bad_epochs, val_m)
            current_score = self._conditional_selection_score(self.cfg, val_m)
            is_best = float(current_score) < float(best_val)
            if is_best:
                best_val = float(current_score)
                bad_epochs = 0
                payload["best_val"] = best_val
                payload["bad_epochs"] = bad_epochs
                self._save_best_checkpoint(out_dir, payload, val_m)
            else:
                bad_epochs += 1
            if float(val_m["loss"]) < best_loss:
                best_loss = float(val_m["loss"])
                self._save_named_best_checkpoint(out_dir, "best_loss.pt", payload, val_m)
            compat = float(val_m.get("scorer_compat_mean", float("-inf")))
            if compat > best_compat:
                best_compat = compat
                self._save_named_best_checkpoint(out_dir, "best_compat.pt", payload, val_m)
            validity = float(val_m.get("seq_validity", float("-inf")))
            if validity > best_validity:
                best_validity = validity
                self._save_named_best_checkpoint(out_dir, "best_validity.pt", payload, val_m)
            self._finalize_epoch(
                out_dir,
                row,
                [
                    ("loss_curve.png", "Conditional Generator Loss", ["train_loss", "val_loss"]),
                    ("perplexity_curve.png", "Conditional Generator Perplexity", ["train_perplexity", "val_perplexity"]),
                    ("sequence_curve.png", "Conditional Generator Sequence Metrics", ["seq_validity", "seq_unique_frac", "seq_distinct_1", "seq_distinct_2"]),
                    ("scorer_curve.png", "Conditional Generator Scorer Summary", ["scorer_compat_mean", "scorer_kd_mean"]),
                    ("grad_norm_curve.png", "Conditional Generator Gradient Norm", ["grad_norm"]),
                    ("skip_curve.png", "Conditional Generator Skipped Steps", ["skipped_steps"]),
                    ("lr_curve.png", "Conditional Generator LR", ["lr"]),
                ],
            )
            if self._should_early_stop(epoch, bad_epochs):
                print(f"[ConditionalGenerator] Early stopping triggered at epoch {epoch}.")
                break


class DPOTrainer(_BaseGeneratorTrainer):
    def __init__(self, cfg: DPOConfig, reference_model: Optional[SiteConditionedGeneratorModel] = None, device: str = "cuda"):
        super().__init__(device=device)
        self.cfg = cfg
        self.model = SiteConditionedGeneratorModel(cfg.generator).to(self.device)
        self.optim = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scheduler = None
        self.reference_model = reference_model
        if bool(getattr(cfg, "use_ema", False)):
            self.ema_model = EMATeacher(self.model, decay=float(getattr(cfg, "ema_decay", 0.999))).to(self.device)
        if str(self.cfg.reference_mode) == "frozen_init" and self.reference_model is None:
            init_ckpt = str(getattr(self.cfg, "init_ckpt", "") or "").strip()
            if not init_ckpt:
                raise ValueError("DPOConfig.reference_mode='frozen_init' requires init_ckpt to build a frozen reference model.")
            generator_ckpt = str(getattr(self.cfg, "generator_ckpt", "") or "").strip()
            if generator_ckpt and Path(generator_ckpt) != Path(init_ckpt):
                raise ValueError(
                    "For reference_mode='frozen_init', generator_ckpt and init_ckpt must match. "
                    f"Got generator_ckpt={generator_ckpt!r}, init_ckpt={init_ckpt!r}."
                )
            ref_ckpt = load_checkpoint(init_ckpt, self.device)
            state_dict = ref_ckpt.get("generator_state_dict") or ref_ckpt.get("model_state_dict") or ref_ckpt.get("state_dict")
            if state_dict is None and all(isinstance(v, torch.Tensor) for v in ref_ckpt.values()):
                state_dict = ref_ckpt
            if state_dict is None:
                raise ValueError(f"Could not build frozen reference model from checkpoint: {init_ckpt}")
            self.reference_model = SiteConditionedGeneratorModel(cfg.generator).to(self.device)
            self.reference_model.load_state_dict(state_dict, strict=False)
        if self.reference_model is not None:
            self.reference_model.eval()
            for p in self.reference_model.parameters():
                p.requires_grad_(False)

    def build_loader(self, preference_rows) -> DataLoader:
        ds = DPOPreferenceDataset(preference_rows)
        return DataLoader(
            ds,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            collate_fn=collate_generator_dpo,
        )

    def training_step(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """Returns (loss, diagnostics_dict)."""
        site_emb = batch["site_emb"].to(self.device)
        site_mask = batch.get("site_mask")
        if site_mask is not None:
            site_mask = site_mask.to(self.device)
        win_inp = batch["winner_input_tokens"].to(self.device)
        win_tgt = batch["winner_target_tokens"].to(self.device)
        los_inp = batch["loser_input_tokens"].to(self.device)
        los_tgt = batch["loser_target_tokens"].to(self.device)
        pol_win = self.model.log_prob(win_inp, win_tgt, site_emb=site_emb, site_mask=site_mask)
        pol_los = self.model.log_prob(los_inp, los_tgt, site_emb=site_emb, site_mask=site_mask)
        if self.reference_model is None:
            raise RuntimeError("DPOTrainer.reference_model is required. Build a frozen reference model before training.")
        with torch.no_grad():
            ref_win = self.reference_model.log_prob(win_inp, win_tgt, site_emb=site_emb, site_mask=site_mask)
            ref_los = self.reference_model.log_prob(los_inp, los_tgt, site_emb=site_emb, site_mask=site_mask)

        # Soft labels: weight by reward gap
        reward_margin = None
        if bool(getattr(self.cfg, "use_soft_labels", False)):
            reward_margin = batch.get("reward_margin")
            if reward_margin is not None:
                reward_margin = reward_margin.to(self.device)

        loss = dpo_loss(pol_win, pol_los, ref_win, ref_los, beta=self.cfg.beta, reward_margin=reward_margin)

        # KL regularisation: penalise policy drifting from reference
        lambda_kl = float(getattr(self.cfg, "lambda_kl_reg", 0.0))
        kl_div = 0.5 * ((pol_win - ref_win).pow(2).mean() + (pol_los - ref_los).pow(2).mean())
        if lambda_kl > 0:
            loss = loss + lambda_kl * kl_div

        diagnostics = {"kl_div": float(kl_div.detach())}
        return loss, diagnostics

    def _run_loader(self, loader: DataLoader, train: bool, epoch: int) -> dict:
        self.model.train(mode=train)
        total_loss = 0.0
        total_batches = 0
        grad_norm_sum = 0.0
        grad_norm_steps = 0
        skipped_steps = 0
        kl_div_sum = 0.0
        desc = f"{'Train' if train else 'Val'} DPO E{epoch}"
        if train:
            self.optim.zero_grad(set_to_none=True)
        for step, batch in enumerate(tqdm(loader, desc=desc, disable=self.cfg.disable_tqdm, dynamic_ncols=True), start=1):
            with amp.autocast("cuda", enabled=(self.device.type == "cuda" and self.cfg.use_amp)):
                loss, diag = self.training_step(batch)
            if train and not torch.isfinite(loss):
                self.optim.zero_grad(set_to_none=True)
                skipped_steps += 1
                continue
            total_loss += float(loss.detach())
            kl_div_sum += float(diag.get("kl_div", 0.0))
            total_batches += 1
            if train:
                scaled_loss = loss / max(1, self.cfg.grad_accum_steps)
                self.scaler.scale(scaled_loss).backward()
                if step % max(1, self.cfg.grad_accum_steps) == 0 or step == len(loader):
                    norm = self._optimizer_step()
                    if math.isfinite(norm):
                        grad_norm_sum += norm
                        grad_norm_steps += 1
                    else:
                        skipped_steps += 1
        avg_loss = total_loss / max(1, total_batches)
        avg_grad_norm = grad_norm_sum / max(1, grad_norm_steps)
        avg_kl_div = kl_div_sum / max(1, total_batches)
        return {"loss": avg_loss, "grad_norm": avg_grad_norm, "skipped_steps": skipped_steps, "kl_div": avg_kl_div}

    @torch.no_grad()
    def _validation_generation_metrics(self, loader: DataLoader | None) -> dict:
        if loader is None:
            return compute_sequence_metrics(
                [],
                min_len=max(1, int(self.cfg.min_candidate_length)),
                max_len=min(int(self.cfg.generator.max_seq_len), int(self.cfg.max_candidate_length)),
                allow_n=False,
            )
        from ..data.generator_data import decode_generator_tokens, clean_dna_sequence

        seqs: list[str] = []
        remaining = max(1, int(self.cfg.validation_num_generate))
        for batch in loader:
            if remaining <= 0:
                break
            site_emb = batch["site_emb"].to(self.device)
            site_mask = batch.get("site_mask")
            if site_mask is not None:
                site_mask = site_mask.to(self.device)
            take = min(site_emb.size(0), remaining)
            mask_take = site_mask[:take] if site_mask is not None else None
            toks = self.model.generate(
                site_emb=site_emb[:take],
                site_mask=mask_take,
                num_return_sequences=1,
                max_new_tokens=self.cfg.generator.max_seq_len,
            )
            seqs.extend(clean_dna_sequence(decode_generator_tokens(row)) for row in toks)
            remaining -= take
        return compute_sequence_metrics(
            seqs,
            min_len=max(1, int(self.cfg.min_candidate_length)),
            max_len=min(int(self.cfg.generator.max_seq_len), int(self.cfg.max_candidate_length)),
            allow_n=False,
        )

    def _filter_preference_data(self, preference_rows: pd.DataFrame) -> pd.DataFrame:
        """Percentile-based data filtering: drop noisy pairs with small reward gaps."""
        pct = float(getattr(self.cfg, "min_reward_gap_percentile", 0.0))
        if pct <= 0 or "winner_reward" not in preference_rows.columns or "loser_reward" not in preference_rows.columns:
            return preference_rows
        gaps = (preference_rows["winner_reward"] - preference_rows["loser_reward"]).abs()
        threshold = float(gaps.quantile(pct / 100.0))
        before = len(preference_rows)
        filtered = preference_rows[gaps >= threshold].copy()
        print(
            f"[DPO] Data filtering: kept {len(filtered)}/{before} pairs "
            f"(gap >= {threshold:.4f}, p{pct:.0f})"
        )
        return filtered

    def run(self, preference_rows) -> None:
        out_dir = Path(self.cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self._save_config(out_dir, self.cfg.to_dict())
        write_hparams_bundle(out_dir, self.cfg.to_dict())

        # --- Data filtering (percentile-based) ---
        if isinstance(preference_rows, pd.DataFrame):
            preference_rows = self._filter_preference_data(preference_rows)
            # Log reward gap stats for diagnostics
            if "winner_reward" in preference_rows.columns and "loser_reward" in preference_rows.columns:
                gaps = (preference_rows["winner_reward"] - preference_rows["loser_reward"]).abs()
                print(
                    f"[DPO] Reward gap stats — mean: {gaps.mean():.4f}, "
                    f"median: {gaps.median():.4f}, min: {gaps.min():.4f}, max: {gaps.max():.4f}"
                )

        from ..data.integrity import preference_holdout

        initial = DPOPreferenceDataset(preference_rows).df
        train_rows, val_rows = preference_holdout(initial, self.cfg.seed)
        train_ds = DPOPreferenceDataset(train_rows)
        val_ds = DPOPreferenceDataset(val_rows)
        held_sites = set(val_rows["sample_id"])
        train_loader = DataLoader(train_ds, batch_size=self.cfg.batch_size, shuffle=True, num_workers=self.cfg.num_workers, collate_fn=collate_generator_dpo)
        val_loader = None if val_ds is None else DataLoader(val_ds, batch_size=self.cfg.batch_size, shuffle=False, num_workers=self.cfg.num_workers, collate_fn=collate_generator_dpo)
        self.scheduler = self._build_scheduler(self.optim, len(train_loader), self.cfg.grad_accum_steps, self.cfg.epochs, self.cfg.warmup_ratio, self.cfg.min_lr_ratio)

        start_epoch, best_val, bad_epochs = self._restore_checkpoint_if_needed(out_dir)
        rebuild_freq = getattr(self.cfg, "rebuild_preferences_every_n_epochs", 0)

        for epoch in range(start_epoch, int(self.cfg.epochs) + 1):
            if rebuild_freq > 0 and epoch > start_epoch and (epoch - 1) % rebuild_freq == 0:
                print(f"[GeneratorDPO] W4: Iterative DPO rebuild at epoch {epoch}...")
                pref_path = out_dir / f"preferences_ep{epoch}.parquet"
                
                # Save current weights to latest.pt so generator uses it for inference
                payload = self._save_checkpoint(out_dir, epoch-1, self.model, self.optim, self.scheduler, best_val, bad_epochs, {"loss": best_val})
                
                # Overwrite config's generator ckpt pointer for the builder
                orig_gen_ckpt = self.cfg.generator_ckpt
                self.cfg.generator_ckpt = str(out_dir / "latest.pt")
                build_and_save_dpo_preferences(self.cfg, output_path=pref_path)
                self.cfg.generator_ckpt = orig_gen_ckpt
                
                # Rebuild loaders (apply data filtering to rebuilt data as well)
                rebuilt_df = pd.read_parquet(pref_path)
                rebuilt_df = self._filter_preference_data(rebuilt_df)
                # Keep validation pairs immutable across refreshes.
                refreshed, _ = preference_holdout(rebuilt_df, self.cfg.seed, held_sites)
                train_ds = DPOPreferenceDataset(refreshed)
                train_loader = DataLoader(train_ds, batch_size=self.cfg.batch_size, shuffle=True, num_workers=self.cfg.num_workers, collate_fn=collate_generator_dpo)

                # Rebuild scheduler for the remaining epochs with zero warmup
                remaining_epochs = int(self.cfg.epochs) - epoch + 1
                self.scheduler = self._build_scheduler(self.optim, len(train_loader), self.cfg.grad_accum_steps, remaining_epochs, 0.0, self.cfg.min_lr_ratio)

            train_m = self._run_loader(train_loader, train=True, epoch=epoch)
            val_m = train_m if val_loader is None else self._run_loader(val_loader, train=False, epoch=epoch)
            val_m.update(self._validation_generation_metrics(val_loader))
            row = {
                "epoch": epoch,
                "train_loss": train_m["loss"],
                "val_loss": val_m["loss"],
                "seq_validity": val_m["seq_validity"],
                "seq_unique_frac": val_m["seq_unique_frac"],
                "seq_distinct_1": val_m["seq_distinct_1"],
                "seq_distinct_2": val_m["seq_distinct_2"],
                "grad_norm": float(train_m.get("grad_norm", 0.0)),
                "skipped_steps": int(train_m.get("skipped_steps", 0)),
                "kl_div": float(train_m.get("kl_div", 0.0)),
                "lr": float(self.optim.param_groups[0]["lr"]),
            }
            payload = self._save_checkpoint(out_dir, epoch, self.model, self.optim, self.scheduler, best_val, bad_epochs, val_m)
            is_best = float(val_m["loss"]) < float(best_val)
            if is_best:
                best_val = float(val_m["loss"])
                bad_epochs = 0
                payload["best_val"] = best_val
                payload["bad_epochs"] = bad_epochs
                self._save_best_checkpoint(out_dir, payload, val_m)
            else:
                bad_epochs += 1
            self._finalize_epoch(
                out_dir,
                row,
                [
                    ("loss_curve.png", "Generator DPO Loss", ["train_loss", "val_loss"]),
                    ("sequence_curve.png", "Generator DPO Sequence Metrics", ["seq_validity", "seq_unique_frac", "seq_distinct_1", "seq_distinct_2"]),
                    ("grad_norm_curve.png", "Generator DPO Gradient Norm", ["grad_norm"]),
                    ("skip_curve.png", "Generator DPO Skipped Steps", ["skipped_steps"]),
                    ("kl_div_curve.png", "Generator DPO KL Divergence", ["kl_div"]),
                    ("lr_curve.png", "Generator DPO LR", ["lr"]),
                ],
            )
            if self._should_early_stop(epoch, bad_epochs):
                print(f"[GeneratorDPO] Early stopping triggered at epoch {epoch}.")
                break
