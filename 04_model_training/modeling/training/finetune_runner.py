"""
finetune_runner.py
==================
Finetune loop (Stage 1 + Stage 2).
"""
from __future__ import annotations
import gc
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from ..data.integrity import resolve_graph_paths
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from ..config.model_config import FinetuneRunConfig
from ..models.dual_tower import DualTowerModel
from ..losses.loss_combiner import FinetuneStage1LossCombiner, FinetuneStage2LossCombiner
from ..losses.rdrop import compute_rdrop_loss
from ..evaluation.metrics import compute_pair_accuracy_by_type, compute_kd_metrics
from .memory_bank import MemoryBank
from .scheduler import get_lr_scheduler
from ..utils.seed import set_seed, seed_worker, make_generator, capture_rng_state, restore_rng_state
from ..utils.optim import build_adamw_param_groups
from ..utils.ema import EMATeacher
from ..utils.checkpoint import save_checkpoint, load_checkpoint, build_checkpoint, restore_models
from ..utils.training_artifacts import save_training_plots, upsert_history_row, write_hparams_bundle
from ..data.schema_validator import validate_finetune_data
from ..data.finetune_dataset import FinetunePositiveDataset, FinetunePairDataset
from ..data.collators import collate_finetune_positive, collate_finetune_pairs


def _split_groups(groups: list[str], val_split: float, seed: int) -> tuple[set[str], set[str]]:
    uniq = sorted(set(str(g) for g in groups if g))
    rng = np.random.default_rng(int(seed))
    rng.shuffle(uniq)
    n_val = max(1, int(round(len(uniq) * max(0.0, float(val_split))))) if len(uniq) > 1 else 0
    val_groups = set(uniq[:n_val])
    train_groups = set(uniq[n_val:]) if n_val > 0 else set(uniq)
    return train_groups, val_groups

def _to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    elif isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_to_device(v, device) for v in obj]
    return obj

def _compute_kd_stats(df: pd.DataFrame) -> tuple[float, float]:
    vals = pd.to_numeric(df.loc[df["has_kd_supervision"] > 0, "kd_nm"], errors="coerce")
    vals = vals[np.isfinite(vals.to_numpy())]
    if len(vals) == 0:
        return 0.0, 1.0
    arr = np.log1p(vals.to_numpy(dtype=np.float32))
    return float(arr.mean()), max(float(arr.std()), 1e-6)


def _augment_graph(graph: dict, cfg) -> dict:
    if not bool(getattr(cfg, "augment", False)):
        return graph
    out = {k: v for k, v in graph.items()}
    pos_std = float(getattr(cfg, "aug_lock_noise_std", 0.0))
    if pos_std > 0.0 and isinstance(out.get("pos"), torch.Tensor):
        out["pos"] = out["pos"] + torch.randn_like(out["pos"]) * pos_std
    edge_dropout = float(getattr(cfg, "aug_edge_dropout", 0.0))
    if edge_dropout > 0.0 and isinstance(out.get("edge_index"), torch.Tensor):
        edge_count = int(out["edge_index"].size(1)) if out["edge_index"].dim() == 2 else 0
        if edge_count > 0:
            keep_mask = torch.rand(edge_count, device=out["edge_index"].device) >= edge_dropout
            out["edge_index"] = out["edge_index"][:, keep_mask]
            if isinstance(out.get("edge_attr"), torch.Tensor) and out["edge_attr"].dim() > 0:
                out["edge_attr"] = out["edge_attr"][keep_mask]
    esm_dropout = float(getattr(cfg, "aug_esm_dropout", 0.0))
    if esm_dropout > 0.0 and isinstance(out.get("x_esm"), torch.Tensor):
        keep_feat = (torch.rand_like(out["x_esm"]) >= esm_dropout).to(out["x_esm"].dtype)
        out["x_esm"] = out["x_esm"] * keep_feat
    return out


def _override_dropout(module: nn.Module, p: float) -> None:
    p = float(max(0.0, min(0.95, p)))
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Dropout):
            setattr(module, name, nn.Dropout(p=p))
        else:
            _override_dropout(child, p)


def _drop_contradictory_same_site_negatives(pair_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    """Drop ranking pairs whose negative site is actually a known positive site.

    Stage-2 ranking uses a fixed aptamer sequence and compares a correct site against a
    wrong site. The negative is invalid if its site_id belongs to the positive-site set
    of (pure_protein_id, pair_key_sequence).
    """
    if pair_df.empty:
        return pair_df
    if "hard_negative_type" not in pair_df.columns:
        return pair_df

    same_mask = pair_df["hard_negative_type"].astype(str) == "same_pdb_other_dna_site"
    if not bool(same_mask.any()):
        return pair_df

    meta_cols = [c for c in ["sample_id", "pure_protein_id", "aptamer_sequence_model", "site_id"] if c in meta_df.columns]
    if "sample_id" not in meta_cols or "aptamer_sequence_model" not in meta_cols or "site_id" not in meta_cols:
        return pair_df

    lookup = meta_df[meta_cols].copy()
    lookup["sample_id"] = lookup["sample_id"].astype(str)
    lookup["pure_protein_id"] = lookup["pure_protein_id"].astype(str)
    lookup["aptamer_sequence_model"] = lookup["aptamer_sequence_model"].astype(str)
    lookup["site_id"] = lookup["site_id"].astype(str)
    positive_site_lookup = {
        (str(protein_id), str(apt_seq)): set(sub["site_id"].astype(str).tolist())
        for (protein_id, apt_seq), sub in lookup.groupby(["pure_protein_id", "aptamer_sequence_model"], dropna=False)
    }
    same_pairs = pair_df.loc[same_mask].copy()
    same_pairs = same_pairs.merge(lookup.add_prefix("anchor_"), left_on="anchor_sample_id", right_on="anchor_sample_id", how="left")
    if "negative_site_id" not in same_pairs.columns:
        same_pairs = same_pairs.merge(
            lookup[["sample_id", "site_id"]].rename(columns={"sample_id": "negative_sample_id", "site_id": "negative_site_id"}),
            on="negative_sample_id",
            how="left",
        )
    same_pairs["anchor_pure_protein_id"] = same_pairs["anchor_pure_protein_id"].astype(str)
    same_pairs["pair_key_sequence"] = same_pairs["pair_key_sequence"].astype(str)
    same_pairs["negative_site_id"] = same_pairs["negative_site_id"].astype(str)
    contradictory = same_pairs.apply(
        lambda row: row["negative_site_id"] in positive_site_lookup.get(
            (row["anchor_pure_protein_id"], row["pair_key_sequence"]),
            set(),
        ),
        axis=1,
    )

    drop_keys = set(
        zip(
            same_pairs.loc[contradictory, "anchor_sample_id"].astype(str),
            same_pairs.loc[contradictory, "negative_sample_id"].astype(str),
        )
    )
    if not drop_keys:
        return pair_df

    keep_mask = [
        (str(a), str(n)) not in drop_keys
        for a, n in zip(pair_df["anchor_sample_id"].astype(str), pair_df["negative_sample_id"].astype(str))
    ]
    dropped = int(len(pair_df) - sum(keep_mask))
    if dropped > 0:
        print(
            f"[FinetuneRunner] Dropped {dropped} contradictory same-site negatives "
            f"where anchor and negative are both positives for the same aptamer."
        )
    return pair_df.loc[keep_mask].reset_index(drop=True)


class FinetuneRunner:
    def __init__(self, cfg: FinetuneRunConfig, device: torch.device | str = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device)
        self.out_dir = Path(cfg.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        set_seed(cfg.seed)

        self.model = DualTowerModel(self.cfg.protein, self.cfg.dna, self.cfg.heads).to(self.device)
        self.memory_bank = MemoryBank(self.cfg.training.memory_bank_size, self.cfg.heads.seq_map_dim, self.device)
        self.scaler = torch.amp.GradScaler('cuda', enabled=(self.device.type == "cuda" and self.cfg.training.use_amp))
        self.ema_teacher = EMATeacher(self.model, self.cfg.training.ema_decay).to(self.device) if self.cfg.training.use_ema_teacher else None
        self.transfer_teacher = None
        self.seq_map_log_temp = None
        if self.cfg.training.learnable_seq_map_temp:
            self.seq_map_log_temp = nn.Parameter(torch.log(torch.tensor(float(self.cfg.training.seq_map_temp), device=self.device)))
        self._build_transfer_teacher()

    def _effective_selection_metric(self, type_acc: dict[str, tuple[float, int]]) -> str:
        metric = str(self.cfg.selection_metric)
        if metric != "auto":
            return metric
        if self.cfg.training_stage == "stage1":
            return "val_loss"
        same_stats = type_acc.get("same_pdb_other_dna_site")
        if same_stats is not None and int(same_stats[1]) > 0:
            return "val_pair_same_acc"
        if self.cfg.training_stage in {"all", "stage2"}:
            return "val_pair_acc"
        return "val_loss"

    def _build_transfer_teacher(self) -> None:
        if not self.cfg.init_ckpt:
            return
        ckpt_path = Path(self.cfg.init_ckpt)
        if not ckpt_path.is_file():
            return
        teacher = DualTowerModel(self.cfg.protein, self.cfg.dna, self.cfg.heads).to(self.device)
        ckpt = load_checkpoint(ckpt_path, self.device)
        restore_models(
            ckpt,
            protein_tower=teacher.protein_tower,
            dna_tower=teacher.dna_tower,
            compat_head=teacher.compat_head,
            kd_head=teacher.kd_head,
            struct_head=teacher.struct_head,
            seq_map_site_proj=teacher.seq_map_site_proj,
            seq_map_key_proj=teacher.seq_map_key_proj,
        )
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        self.transfer_teacher = teacher

    def _prepare_data(self):
        fdir = Path(self.cfg.feature_dir)
        meta_p = Path(self.cfg.metadata_path) if self.cfg.metadata_path else fdir / "metadata.parquet"
        pair_p = Path(self.cfg.pair_file) if self.cfg.pair_file else fdir / "negatives/hard_negative_pairs.parquet"
        neg_p = Path(self.cfg.negative_samples_path) if self.cfg.negative_samples_path else fdir / "negatives/negative_samples.parquet"

        validate_finetune_data(meta_p, pair_p, neg_p, raise_on_empty=True)

        meta_df = pd.read_parquet(meta_p)
        pair_df = pd.read_parquet(pair_p)
        neg_df = pd.read_parquet(neg_p)

        meta_df = resolve_graph_paths(meta_df, meta_p.parent)
        neg_df = resolve_graph_paths(neg_df, fdir)
        pair_df = _drop_contradictory_same_site_negatives(pair_df, meta_df)

        pair_df = pair_df.merge(meta_df[["sample_id", "split_group"]], left_on="anchor_sample_id", right_on="sample_id", how="left").drop(columns=["sample_id"])

        if self.cfg.training_stage == "stage1":
            pair_df = pair_df.iloc[0:0].copy()
        elif self.cfg.training_stage == "stage2":
            meta_df = meta_df[meta_df["branch"].astype(str) == "rcsb_real"].reset_index(drop=True)
            pair_df = pair_df[pair_df["anchor_sample_id"].isin(set(meta_df["sample_id"]))].reset_index(drop=True)
            neg_keep = set(pair_df["negative_sample_id"].astype(str).tolist())
            neg_df = neg_df[neg_df["sample_id"].astype(str).isin(neg_keep)].reset_index(drop=True)

        if self.cfg.pair_type_filter == "same_only":
            pair_df = pair_df[pair_df["hard_negative_type"].astype(str) == "same_pdb_other_dna_site"].reset_index(drop=True)
        elif self.cfg.pair_type_filter == "ads_only":
            pair_df = pair_df[pair_df["hard_negative_type"].astype(str) == "adsorption_surface"].reset_index(drop=True)

        train_grps, val_grps = _split_groups(meta_df["split_group"].tolist(), self.cfg.training.val_split, self.cfg.seed)
        pos_train = meta_df[meta_df["split_group"].astype(str).isin(train_grps)].reset_index(drop=True)
        pos_val = meta_df[meta_df["split_group"].astype(str).isin(val_grps)].reset_index(drop=True)
        pair_train = pair_df[pair_df["split_group"].astype(str).isin(train_grps)].reset_index(drop=True)
        pair_val = pair_df[pair_df["split_group"].astype(str).isin(val_grps)].reset_index(drop=True)

        if self.cfg.training_stage in {"all", "stage1"} and len(pos_val) == 0:
            raise RuntimeError("Finetune validation split produced zero positive samples. Adjust split_group coverage or val_split.")
        if self.cfg.training_stage in {"all", "stage2"} and len(pair_val) == 0:
            raise RuntimeError("Finetune validation split produced zero pair samples. Adjust split_group coverage or val_split.")

        self.kd_mean, self.kd_std = _compute_kd_stats(pos_train)
        print(
            f"[FinetuneRunner] stage={self.cfg.training_stage} "
            f"pair_type_filter={self.cfg.pair_type_filter} "
            f"pos_train={len(pos_train)} pos_val={len(pos_val)} "
            f"pair_train={len(pair_train)} pair_val={len(pair_val)}"
        )

        self.ds_pos_train = FinetunePositiveDataset(pos_train, not self.cfg.disable_folding_features)
        self.ds_pos_val = FinetunePositiveDataset(pos_val, not self.cfg.disable_folding_features)
        self.ds_pos_train.training_phase = True
        self.ds_pos_val.training_phase = False
        pair_train_sample_ids = set(pair_train["anchor_sample_id"].astype(str)).union(set(pair_train["negative_sample_id"].astype(str)))
        pair_val_sample_ids = set(pair_val["anchor_sample_id"].astype(str)).union(set(pair_val["negative_sample_id"].astype(str)))
        pair_train_lookup_meta = meta_df[meta_df["sample_id"].astype(str).isin(pair_train_sample_ids)].reset_index(drop=True)
        pair_val_lookup_meta = meta_df[meta_df["sample_id"].astype(str).isin(pair_val_sample_ids)].reset_index(drop=True)
        self.ds_pair_train = FinetunePairDataset(pair_train, pair_train_lookup_meta, neg_df, not self.cfg.disable_folding_features)
        self.ds_pair_val = FinetunePairDataset(pair_val, pair_val_lookup_meta, neg_df, not self.cfg.disable_folding_features)
        self.ds_pair_train.training_phase = True
        self.ds_pair_val.training_phase = False

        loader_kwargs = {
            "num_workers": self.cfg.training.num_workers,
            "pin_memory": self.device.type == "cuda",
            "worker_init_fn": seed_worker,
        }
        if self.cfg.training.num_workers > 0:
            loader_kwargs["prefetch_factor"] = self.cfg.training.prefetch_factor
            loader_kwargs["persistent_workers"] = True

        self.pos_train_loader = DataLoader(self.ds_pos_train, batch_size=self.cfg.batch_size_pos, shuffle=True, collate_fn=collate_finetune_positive, generator=make_generator(self.cfg.seed), **loader_kwargs)
        self.pos_val_loader = DataLoader(self.ds_pos_val, batch_size=self.cfg.batch_size_pos, shuffle=False, collate_fn=collate_finetune_positive, generator=make_generator(self.cfg.seed + 1), **loader_kwargs)

        sampler = None
        if self.cfg.pair_balance_types and len(pair_train) > 0:
            wlist = []
            for t in pair_train["hard_negative_type"]:
                if t == "same_pdb_other_dna_site": wlist.append(float(self.cfg.pair_weight_same_site))
                elif t == "adsorption_surface": wlist.append(float(self.cfg.pair_weight_adsorption))
                else: wlist.append(1.0)
            sampler = WeightedRandomSampler(wlist, num_samples=len(wlist), replacement=True)

        self.pair_train_loader = DataLoader(self.ds_pair_train, batch_size=self.cfg.batch_size_pair, shuffle=(sampler is None and len(self.ds_pair_train)>0), sampler=sampler, collate_fn=collate_finetune_pairs, generator=make_generator(self.cfg.seed + 2), **loader_kwargs)
        self.pair_val_loader = DataLoader(self.ds_pair_val, batch_size=self.cfg.batch_size_pair, shuffle=False, collate_fn=collate_finetune_pairs, generator=make_generator(self.cfg.seed + 3), **loader_kwargs)
    
    def _cycle(self, loader):
        it = iter(loader)
        while True:
            try:
                yield next(it)
            except StopIteration:
                it = iter(loader)
                yield next(it)

    def _save(self, epoch: int, best_val: float, best_pair_acc: float, same_acc: float, bad_epochs: int, is_best: bool, val_metrics: dict):
        ckpt = build_checkpoint(
            epoch=epoch, protein_tower=self.model.protein_tower, dna_tower=self.model.dna_tower,
            compat_head=self.model.compat_head, kd_head=self.model.kd_head, struct_head=self.model.struct_head,
            seq_map_site_proj=self.model.seq_map_site_proj, seq_map_key_proj=self.model.seq_map_key_proj,
            optimizer=self.optim, scheduler=self.scheduler, best_val=best_val, best_pair_acc=best_pair_acc,
            scaler=self.scaler, bad_epochs=bad_epochs, config=self.cfg.to_dict(), val_metrics=val_metrics,
            rng_state=capture_rng_state(),
        )
        ckpt["best_pair_same_acc"] = same_acc
        if self.ema_teacher is not None:
            ckpt["ema_model_state_dict"] = self.ema_teacher.state_dict()
        if self.seq_map_log_temp is not None:
            ckpt["seq_map_log_temp"] = self.seq_map_log_temp.detach().cpu()
        save_checkpoint(self.out_dir / "latest.pt", ckpt)
        if is_best:
            save_checkpoint(self.out_dir / "best.pt", ckpt)
            (self.out_dir / "best_metrics.json").write_text(json.dumps(val_metrics, indent=2))

    def _load(self) -> tuple[int, float, float, float, int]:
        if self.cfg.resume:
            ckpt_path = self.out_dir / "latest.pt"
        else:
            if not self.cfg.init_ckpt:
                return 1, float("inf"), 0.0, 0.0, 0
            ckpt_path = Path(self.cfg.init_ckpt)
            
        if not ckpt_path.is_file():
            return 1, float("inf"), 0.0, 0.0, 0
            
        ckpt = load_checkpoint(ckpt_path, self.device)
        restore_models(
            ckpt, protein_tower=self.model.protein_tower, dna_tower=self.model.dna_tower,
            compat_head=self.model.compat_head, kd_head=self.model.kd_head, struct_head=self.model.struct_head,
            seq_map_site_proj=self.model.seq_map_site_proj, seq_map_key_proj=self.model.seq_map_key_proj,
            optimizer=self.optim if self.cfg.resume else None, scheduler=self.scheduler if self.cfg.resume else None,
            scaler=self.scaler if self.cfg.resume else None,
        )
        if self.ema_teacher is not None and "ema_model_state_dict" in ckpt:
            self.ema_teacher.load_state_dict(ckpt["ema_model_state_dict"])
        if self.seq_map_log_temp is not None and "seq_map_log_temp" in ckpt:
            self.seq_map_log_temp.data.copy_(ckpt["seq_map_log_temp"].to(self.device))
        if self.cfg.resume:
            restore_rng_state(ckpt.get("rng_state"))
        if self.cfg.resume:
            return ckpt.get("epoch", 0) + 1, ckpt.get("best_val", float("inf")), ckpt.get("best_pair_acc", 0.0), ckpt.get("best_pair_same_acc", 0.0), ckpt.get("bad_epochs", 0)
        return 1, float("inf"), 0.0, 0.0, 0

    def run(self):
        self._prepare_data()
        if self.cfg.finetune_head_dropout_override > 0:
            _override_dropout(self.model.compat_head, self.cfg.finetune_head_dropout_override)
            _override_dropout(self.model.kd_head, self.cfg.finetune_head_dropout_override)
            _override_dropout(self.model.struct_head, self.cfg.finetune_head_dropout_override)
        if self.cfg.freeze_kd_head:
            for p in self.model.kd_head.parameters():
                p.requires_grad_(False)
        if self.cfg.freeze_struct_head:
            for p in self.model.struct_head.parameters():
                p.requires_grad_(False)

        type_weights_dict = {"same_pdb_other_dna_site": self.cfg.pair_weight_same_site, "adsorption_surface": self.cfg.pair_weight_adsorption}
        comb1 = FinetuneStage1LossCombiner(self.cfg.training, self.kd_mean, self.kd_std)
        comb2 = FinetuneStage2LossCombiner(self.cfg.training, type_weights_dict)

        optim_groups = build_adamw_param_groups(self.model, self.cfg.training.weight_decay)
        if self.seq_map_log_temp is not None:
            optim_groups.append({"params": [self.seq_map_log_temp], "weight_decay": 0.0})
        self.optim = AdamW(optim_groups, lr=self.cfg.training.lr)
        updates_per_ep = max(len(self.pos_train_loader), len(self.pair_train_loader), 1) // max(1, self.cfg.training.grad_accum_steps)
        updates_per_ep = max(1, updates_per_ep)
        total_steps = updates_per_ep * self.cfg.epochs
        warmup = int(self.cfg.training.warmup_ratio * total_steps)
        self.scheduler = get_lr_scheduler(self.optim, total_steps, warmup, self.cfg.training.min_lr_ratio)

        start_ep, best_loss, best_acc, best_same, bad_epochs = self._load()
        self.cfg.save(self.out_dir / "config.json")
        write_hparams_bundle(self.out_dir, self.cfg.to_dict())
        announced_metric = False

        for epoch in range(start_ep, self.cfg.epochs + 1):
            if self.transfer_teacher is not None:
                protein_trainable = epoch >= self.cfg.unfreeze_protein_epoch
                dna_trainable = epoch >= self.cfg.unfreeze_dna_epoch
                for p in self.model.protein_tower.parameters():
                    p.requires_grad = protein_trainable
                for p in self.model.dna_tower.parameters():
                    p.requires_grad = dna_trainable
            elif self.cfg.freeze_backbone_epochs > 0:
                freeze = epoch <= self.cfg.freeze_backbone_epochs
                for p in self.model.protein_tower.parameters(): p.requires_grad = not freeze
                for p in self.model.dna_tower.parameters(): p.requires_grad = not freeze

            self.model.train()
            self.memory_bank.reset()
            self.ds_pair_train.training_phase = True

            pos_iter = self._cycle(self.pos_train_loader)
            pair_iter = self._cycle(self.pair_train_loader) if len(self.pair_train_loader) > 0 else None
            steps = max(len(self.pos_train_loader), len(self.pair_train_loader) if pair_iter else 0, 1)

            train_m = {k: 0.0 for k in ["loss", "pos", "pair", "kd", "struct", "seqm", "nt", "inbatch", "pair_acc", "rdrop"]}
            train_pair_ids: list[int] = []
            train_margins: list[float] = []
            self.optim.zero_grad(set_to_none=True)

            prog = tqdm(range(steps), desc=f"Train E{epoch}", disable=self.cfg.disable_tqdm, dynamic_ncols=True)
            for step in prog:
                batch_pos = next(pos_iter)
                if batch_pos is not None: batch_pos = _to_device(batch_pos, self.device)
                batch_pair = next(pair_iter) if pair_iter else None
                if batch_pair is not None: batch_pair = _to_device(batch_pair, self.device)

                loss = torch.zeros((), device=self.device)
                with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda" and self.cfg.training.use_amp)):
                    if self.cfg.training_stage in {"all", "stage1"} and batch_pos is not None:
                        if self.cfg.training.augment:
                            batch_pos["graph"] = _augment_graph(batch_pos["graph"], self.cfg.training)
                        teacher_out1 = None
                        if self.ema_teacher is not None:
                            with torch.no_grad():
                                teacher_out1 = self.ema_teacher.model(
                                    batch_pos["graph"], batch_pos["seq"], batch_pos["seq_len"], batch_pos["fold"],
                                    return_attn=False, lock_scale=self.cfg.training.lock_feature_scale, esm_scale=self.cfg.training.esm_feature_scale
                                )
                        temp_override = None
                        if self.seq_map_log_temp is not None:
                            temp_override = self.seq_map_log_temp.exp().clamp(
                                min=self.cfg.training.seq_map_temp_min,
                                max=self.cfg.training.seq_map_temp_max,
                            )
                        transfer_teacher_out1 = None
                        if self.transfer_teacher is not None and epoch <= self.cfg.transfer_distill_epochs:
                            with torch.no_grad():
                                transfer_teacher_out1 = self.transfer_teacher(
                                    batch_pos["graph"], batch_pos["seq"], batch_pos["seq_len"], batch_pos["fold"],
                                    return_attn=False, lock_scale=self.cfg.training.lock_feature_scale, esm_scale=self.cfg.training.esm_feature_scale
                                )
                        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda" and self.cfg.training.use_amp)):
                            out1 = self.model(batch_pos["graph"], batch_pos["seq"], batch_pos["seq_len"], batch_pos["fold"], return_attn=True, lock_scale=self.cfg.training.lock_feature_scale, esm_scale=self.cfg.training.esm_feature_scale)
                            rdrop_loss = torch.zeros((), device=self.device)
                            if self.cfg.training_stage == "stage1" and self.cfg.training.lambda_rdrop > 0.0:
                                out1_second = self.model(
                                    batch_pos["graph"], batch_pos["seq"], batch_pos["seq_len"], batch_pos["fold"],
                                    return_attn=False, lock_scale=self.cfg.training.lock_feature_scale, esm_scale=self.cfg.training.esm_feature_scale
                                )
                                rdrop_loss = compute_rdrop_loss(out1["compat_logits"], out1_second["compat_logits"])
                            l1 = comb1(
                                out1, batch_pos, epoch, self.memory_bank, teacher_out=teacher_out1,
                                temp_override=temp_override, transfer_teacher_out=transfer_teacher_out1, rdrop_loss=rdrop_loss,
                            )
                            loss += l1["loss"]
                        for k in train_m:
                            v = l1.get(k, 0.0)
                            train_m[k] += float(v.detach() if isinstance(v, torch.Tensor) else v)

                    if self.cfg.training_stage in {"all", "stage2"} and batch_pair is not None:
                        if self.cfg.training.augment:
                            batch_pair["anchor"] = _augment_graph(batch_pair["anchor"], self.cfg.training)
                            batch_pair["negative"] = _augment_graph(batch_pair["negative"], self.cfg.training)
                        transfer_teacher_out_a = None
                        transfer_teacher_out_n = None
                        if self.transfer_teacher is not None and epoch <= self.cfg.transfer_distill_epochs:
                            with torch.no_grad():
                                transfer_teacher_out_a = self.transfer_teacher(
                                    batch_pair["anchor"], batch_pair["seq"], batch_pair["seq_len"], batch_pair["fold"],
                                    return_attn=False, lock_scale=self.cfg.training.lock_feature_scale, esm_scale=self.cfg.training.esm_feature_scale
                                )
                                transfer_teacher_out_n = self.transfer_teacher(
                                    batch_pair["negative"], batch_pair["seq"], batch_pair["seq_len"], batch_pair["fold"],
                                    return_attn=False, lock_scale=self.cfg.training.lock_feature_scale, esm_scale=self.cfg.training.esm_feature_scale
                                )
                        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda" and self.cfg.training.use_amp)):
                            out_a = self.model(batch_pair["anchor"], batch_pair["seq"], batch_pair["seq_len"], batch_pair["fold"], return_attn=False, lock_scale=self.cfg.training.lock_feature_scale, esm_scale=self.cfg.training.esm_feature_scale)
                            out_n = self.model(batch_pair["negative"], batch_pair["seq"], batch_pair["seq_len"], batch_pair["fold"], return_attn=False, lock_scale=self.cfg.training.lock_feature_scale, esm_scale=self.cfg.training.esm_feature_scale)
                            l2 = comb2(out_a, out_n, batch_pair, epoch, self.model.compat_head, transfer_teacher_out_anchor=transfer_teacher_out_a, transfer_teacher_out_neg=transfer_teacher_out_n)
                            loss += l2["loss"]
                        for k in train_m:
                            v = l2.get(k, 0.0)
                            train_m[k] += float(v.detach() if isinstance(v, torch.Tensor) else v)
                        if self.cfg.training.enable_dynamic_hard_mining:
                            train_pair_ids.extend(batch_pair["pair_row_ids"].detach().cpu().tolist())
                            train_margins.extend((out_a["compat_logits"] - out_n["compat_logits"]).detach().cpu().tolist())

                    if self.cfg.training_stage == "all":
                        loss = loss / 2.0  # simple average if doing both simultaneously

                if not math.isfinite(loss.item()):
                    self.optim.zero_grad(set_to_none=True)
                    continue

                loss = loss / max(1, self.cfg.training.grad_accum_steps)
                self.scaler.scale(loss).backward()
                should_step = ((step + 1) % max(1, self.cfg.training.grad_accum_steps) == 0) or ((step + 1) == steps)
                if should_step:
                    if self.cfg.training.max_grad_norm > 0:
                        self.scaler.unscale_(self.optim)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.training.max_grad_norm)
                    self.scaler.step(self.optim)
                    self.scaler.update()
                    self.scheduler.step()
                    if self.ema_teacher is not None:
                        self.ema_teacher.update(self.model)
                    self.optim.zero_grad(set_to_none=True)

                if (step+1) % 50 == 0:
                    prog.set_postfix(loss=f"{train_m['loss']/(step+1):.4f}", lr=f"{self.scheduler.get_last_lr()[0]:.2e}")

            if self.cfg.training.enable_dynamic_hard_mining and len(train_pair_ids) > 0:
                self.ds_pair_train.update_pair_difficulty(train_pair_ids, train_margins, momentum=self.cfg.training.hard_mining_momentum)

            train_den = max(1, steps)
            train_avg = {f"train_{k}": (train_m[k] / train_den) for k in train_m}

            # --- Validation ---
            self.model.eval()
            self.ds_pair_val.training_phase = False
            val_m = {k: 0.0 for k in ["loss", "pos", "pair", "kd", "struct", "seqm", "nt", "inbatch", "pair_acc"]}
            all_types, all_margins = [], []
            kd_preds, kd_targs = [], []

            pos_val_steps = 0
            pair_val_steps = 0

            with torch.no_grad():
                if self.cfg.training_stage in {"all", "stage1"}:
                    for bp in tqdm(self.pos_val_loader, desc=f"Val1 E{epoch}", disable=self.cfg.disable_tqdm, dynamic_ncols=True):
                        bp = _to_device(bp, self.device)
                        teacher_out1 = None
                        if self.ema_teacher is not None:
                            teacher_out1 = self.ema_teacher.model(bp["graph"], bp["seq"], bp["seq_len"], bp["fold"], return_attn=False)
                        temp_override = None
                        if self.seq_map_log_temp is not None:
                            temp_override = self.seq_map_log_temp.exp().clamp(
                                min=self.cfg.training.seq_map_temp_min,
                                max=self.cfg.training.seq_map_temp_max,
                            )
                        transfer_teacher_out1 = None
                        if self.transfer_teacher is not None and epoch <= self.cfg.transfer_distill_epochs:
                            transfer_teacher_out1 = self.transfer_teacher(bp["graph"], bp["seq"], bp["seq_len"], bp["fold"], return_attn=False)
                        out1 = self.model(bp["graph"], bp["seq"], bp["seq_len"], bp["fold"], return_attn=True)
                        l1 = comb1(out1, bp, epoch, None, teacher_out=teacher_out1, temp_override=temp_override, transfer_teacher_out=transfer_teacher_out1)
                        for k in val_m:
                            v = l1.get(k, 0.0)
                            val_m[k] += float(v.detach() if isinstance(v, torch.Tensor) else v)
                        pos_val_steps += 1
                        mask = bp["has_kd_supervision"] > 0
                        if mask.sum() > 0:
                            p = out1["kd_pred"][mask].cpu().tolist()
                            t = ((torch.log1p(bp["kd_nm"][mask].clamp(min=0.0)) - self.kd_mean)/self.kd_std).cpu().tolist()
                            kd_preds.extend(p)
                            kd_targs.extend(t)

                if self.cfg.training_stage in {"all", "stage2"}:
                    for bpair in tqdm(self.pair_val_loader, desc=f"Val2 E{epoch}", disable=self.cfg.disable_tqdm, dynamic_ncols=True):
                        bpair = _to_device(bpair, self.device)
                        transfer_teacher_out_a = None
                        transfer_teacher_out_n = None
                        if self.transfer_teacher is not None and epoch <= self.cfg.transfer_distill_epochs:
                            transfer_teacher_out_a = self.transfer_teacher(bpair["anchor"], bpair["seq"], bpair["seq_len"], bpair["fold"], return_attn=False)
                            transfer_teacher_out_n = self.transfer_teacher(bpair["negative"], bpair["seq"], bpair["seq_len"], bpair["fold"], return_attn=False)
                        out_a = self.model(bpair["anchor"], bpair["seq"], bpair["seq_len"], bpair["fold"], return_attn=False)
                        out_n = self.model(bpair["negative"], bpair["seq"], bpair["seq_len"], bpair["fold"], return_attn=False)
                        l2 = comb2(out_a, out_n, bpair, epoch, self.model.compat_head, transfer_teacher_out_anchor=transfer_teacher_out_a, transfer_teacher_out_neg=transfer_teacher_out_n)
                        for k in val_m:
                            v = l2.get(k, 0.0)
                            val_m[k] += float(v.detach() if isinstance(v, torch.Tensor) else v)
                        pair_val_steps += 1
                        all_types.extend(bpair["hard_negative_type"])
                        all_margins.extend((out_a["compat_logits"] - out_n["compat_logits"]).cpu().tolist())

            if self.cfg.training_stage in {"all", "stage1"}:
                for k in ["loss", "pos", "kd", "struct", "seqm", "nt"]:
                    val_m[k] /= max(1, pos_val_steps)
            if self.cfg.training_stage in {"all", "stage2"}:
                for k in ["pair", "inbatch", "pair_acc"]:
                    val_m[k] /= max(1, pair_val_steps)

            if self.cfg.training_stage == "all":
                val_m["loss"] = 0.5 * (
                    (val_m["pos"] * self.cfg.training.lambda_pos_bce)
                    + (val_m["kd"] * self.cfg.training.lambda_kd)
                    + (val_m["struct"] * self.cfg.training.lambda_struct)
                    + (val_m["seqm"] * self.cfg.training.lambda_seq_map)
                    + (val_m["nt"] * self.cfg.training.lambda_nt_attn)
                    + val_m["pair"]
                    + self.cfg.training.lambda_inbatch * val_m["inbatch"]
                )
            elif self.cfg.training_stage == "stage1":
                val_m["loss"] = (
                    (val_m["pos"] * self.cfg.training.lambda_pos_bce)
                    + (val_m["kd"] * self.cfg.training.lambda_kd)
                    + (val_m["struct"] * self.cfg.training.lambda_struct)
                    + (val_m["seqm"] * self.cfg.training.lambda_seq_map)
                    + (val_m["nt"] * self.cfg.training.lambda_nt_attn)
                )
            elif self.cfg.training_stage == "stage2":
                val_m["loss"] = val_m["pair"] + self.cfg.training.lambda_inbatch * val_m["inbatch"]

            kd_r, kd_mae = compute_kd_metrics(kd_preds, kd_targs)
            type_acc = compute_pair_accuracy_by_type(all_types, all_margins)
            val_m["kd_r"] = kd_r
            val_m["kd_mae"] = kd_mae

            print(f"[E{epoch}] Val Loss: {val_m['loss']:.4f} | KD(r): {kd_r:.3f}")
            if self.seq_map_log_temp is not None:
                print(f"  seq_map_temp: {float(self.seq_map_log_temp.exp().clamp(min=self.cfg.training.seq_map_temp_min, max=self.cfg.training.seq_map_temp_max).item()):.4f}")
            same_val = 0.0
            if type_acc:
                for t, (acc, n) in type_acc.items():
                    print(f"  {t}: {acc:.4f} ({n})")
                    if t == "same_pdb_other_dna_site":
                        same_val = acc

            effective_metric = self._effective_selection_metric(type_acc)
            if not announced_metric:
                print(f"[FinetuneRunner] selection_metric={effective_metric}")
                announced_metric = True
            is_best = False
            if effective_metric == "val_loss" and val_m["loss"] < best_loss - 1e-4:
                is_best = True
                best_loss = val_m["loss"]
                bad_epochs = 0
            elif effective_metric == "val_pair_acc" and val_m["pair_acc"] > best_acc + 1e-4:
                is_best = True
                best_acc = val_m["pair_acc"]
                bad_epochs = 0
            elif effective_metric == "val_pair_same_acc" and same_val > best_same + 1e-4:
                is_best = True
                best_same = same_val
                bad_epochs = 0
            else:
                bad_epochs += 1

            self._save(epoch, best_loss, best_acc, best_same, bad_epochs, is_best, val_m)
            history_row = {
                "epoch": epoch,
                "lr": float(self.scheduler.get_last_lr()[0]),
                **train_avg,
                "val_loss": float(val_m["loss"]),
                "val_pair_acc": float(val_m["pair_acc"]),
                "val_kd_r": float(kd_r),
            }
            if self.seq_map_log_temp is not None:
                history_row["seq_map_temp"] = float(self.seq_map_log_temp.exp().clamp(min=self.cfg.training.seq_map_temp_min, max=self.cfg.training.seq_map_temp_max).item())
            for t, (acc, _n) in type_acc.items():
                history_row[f"val_type_acc_{t}"] = float(acc)
            history = upsert_history_row(self.out_dir, history_row)
            save_training_plots(
                self.out_dir,
                history,
                [
                    ("loss_curve.png", "Finetune Loss", ["train_loss", "val_loss", "train_pair", "train_pos"]),
                    ("accuracy_curve.png", "Finetune Accuracy", ["val_pair_acc", "val_kd_r", "val_type_acc_same_pdb_other_dna_site", "val_type_acc_adsorption_surface"]),
                    ("lr_temp_curve.png", "Finetune LR / Temp", ["lr", "seq_map_temp"]),
                ],
            )
            if epoch >= self.cfg.early_stop_start and bad_epochs >= self.cfg.early_stop_patience:
                print(f"[FinetuneRunner] Early stopping triggered after {epoch} epochs.")
                break
        print("[FinetuneRunner] Finished.")
