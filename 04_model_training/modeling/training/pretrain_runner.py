"""
pretrain_runner.py
==================
Encapsulates the pre-training loop.
"""
from __future__ import annotations
import gc
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np
from tqdm import tqdm

from ..config.model_config import PretrainRunConfig
from ..models.dual_tower import DualTowerModel
from ..losses.loss_combiner import PretrainLossCombiner
from ..evaluation.metrics import compute_pair_accuracy_by_type, compute_site_vs_hotspot_accuracy
from .memory_bank import MemoryBank
from .scheduler import get_lr_scheduler
from ..utils.seed import set_seed, seed_worker, make_generator, capture_rng_state, restore_rng_state
from ..utils.optim import build_adamw_param_groups
from ..utils.ema import EMATeacher
from ..utils.checkpoint import save_checkpoint, load_checkpoint, build_checkpoint, restore_models
from ..utils.training_artifacts import save_training_plots, upsert_history_row, write_hparams_bundle
from ..data.schema_validator import validate_pretrain_data
from ..data.pretrain_dataset import PretrainPairDataset
from ..data.collators import collate_pretrain_pairs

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

class PretrainRunner:
    def __init__(self, cfg: PretrainRunConfig, device: torch.device | str = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device)
        self.out_dir = Path(cfg.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        set_seed(cfg.training.seed)
        self._build_model()
        self._build_loss()

    def _build_model(self):
        self.model = DualTowerModel(self.cfg.protein, self.cfg.dna, self.cfg.heads).to(self.device)
        self.memory_bank = MemoryBank(self.cfg.training.memory_bank_size, self.cfg.heads.seq_map_dim, self.device)
        self.scaler = torch.amp.GradScaler('cuda', enabled=(self.device.type == "cuda" and self.cfg.training.use_amp))
        self.ema_teacher = EMATeacher(self.model, self.cfg.training.ema_decay).to(self.device) if self.cfg.training.use_ema_teacher else None
        self.seq_map_log_temp = None
        if self.cfg.training.learnable_seq_map_temp:
            self.seq_map_log_temp = nn.Parameter(torch.log(torch.tensor(float(self.cfg.training.seq_map_temp), device=self.device)))

    def _build_loss(self):
        self.loss_combiner = PretrainLossCombiner(self.cfg.training)

    def _prepare_data(self):
        print(f"[PretrainRunner] Validating data schemas...")
        validate_pretrain_data(
            graph_dir=self.cfg.graph_root,
            metadata_path=self.cfg.metadata_path,
            pair_file=self.cfg.pair_file,
            nt_supervision_path=self.cfg.nt_supervision_path,
            raise_on_empty=True,
        )

        full_ds = PretrainPairDataset(
            graph_dir=self.cfg.graph_root,
            pair_file=self.cfg.pair_file,
            metadata_path=self.cfg.metadata_path,
            nt_supervision_path=self.cfg.nt_supervision_path,
            sample_mode=self.cfg.sample_mode,
            negatives_per_anchor_per_epoch=self.cfg.negatives_per_anchor_per_epoch,
            max_pairs=self.cfg.max_pairs,
            seed=self.cfg.training.seed,
            graph_cache_size=self.cfg.training.graph_cache_size,
        )

        df = full_ds._df_pair_rows
        if self.cfg.group_split and "pdb_id" in df.columns:
            train_pdbs, val_pdbs = _split_groups(df["pdb_id"].tolist(), self.cfg.training.val_split, self.cfg.training.seed)
            train_anchors = set(df[df["pdb_id"].astype(str).isin(train_pdbs)]["anchor_sample_id"].astype(str))
            val_anchors = set(df[df["pdb_id"].astype(str).isin(val_pdbs)]["anchor_sample_id"].astype(str))
        else:
            all_anchors = df["anchor_sample_id"].astype(str).unique()
            n = len(all_anchors)
            n_val = int(n * self.cfg.training.val_split)
            n_val = max(1, n_val) if n_val > 0 else 0
            indices = np.random.default_rng(self.cfg.training.seed).permutation(n)
            val_anchors = set(all_anchors[indices[:n_val]])
            train_anchors = set(all_anchors) - val_anchors

        self.ds_train = PretrainPairDataset(
            graph_dir=self.cfg.graph_root, pair_file=self.cfg.pair_file, metadata_path=self.cfg.metadata_path,
            nt_supervision_path=self.cfg.nt_supervision_path, sample_mode=self.cfg.sample_mode,
            negatives_per_anchor_per_epoch=self.cfg.negatives_per_anchor_per_epoch,
            seed=self.cfg.training.seed, graph_cache_size=self.cfg.training.graph_cache_size,
        )
        self.ds_train.filter_by_anchor_ids(train_anchors)

        self.ds_val = PretrainPairDataset(
            graph_dir=self.cfg.graph_root, pair_file=self.cfg.pair_file, metadata_path=self.cfg.metadata_path,
            nt_supervision_path=self.cfg.nt_supervision_path, sample_mode=self.cfg.sample_mode,
            negatives_per_anchor_per_epoch=self.cfg.negatives_per_anchor_per_epoch,
            seed=self.cfg.training.seed, graph_cache_size=self.cfg.training.graph_cache_size,
        )
        self.ds_val.filter_by_anchor_ids(val_anchors)
        self.ds_val.training_phase = False

        print(f"[PretrainRunner] Split: train={len(self.ds_train)} val={len(self.ds_val)}")

        loader_kwargs = {"num_workers": self.cfg.training.num_workers, "pin_memory": self.device.type == "cuda",
                         "collate_fn": collate_pretrain_pairs, "worker_init_fn": seed_worker,
                         "generator": make_generator(self.cfg.training.seed)}
        if self.cfg.training.num_workers > 0:
            loader_kwargs["prefetch_factor"] = self.cfg.training.prefetch_factor
            loader_kwargs["persistent_workers"] = True

        sampler = None
        if self.cfg.training.weighted_sampler:
            weights = []
            for t in self.ds_train.df_pairs["hard_negative_type"]:
                w = self.cfg.training.sampler_base_weight
                if "same_pdb" in t or "other_site" in t or "risk" in t:
                    w = self.cfg.training.type_boost_strict
                elif "adsorption" in t or "hotspot" in t:
                    w = self.cfg.training.type_boost_relaxed
                weights.append(w)
            sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

        self.train_loader = DataLoader(self.ds_train, batch_size=self.cfg.training.batch_size,
                                       shuffle=(sampler is None), sampler=sampler, **loader_kwargs)
        self.val_loader = DataLoader(self.ds_val, batch_size=self.cfg.training.batch_size, shuffle=False, **loader_kwargs)

    def _save(self, epoch: int, best_val: float, best_val_ref: float, best_pair_acc: float, bad_epochs: int, is_best: bool, val_metrics: dict):
        ckpt = build_checkpoint(
            epoch=epoch, protein_tower=self.model.protein_tower, dna_tower=self.model.dna_tower,
            compat_head=self.model.compat_head, kd_head=self.model.kd_head, struct_head=self.model.struct_head,
            seq_map_site_proj=self.model.seq_map_site_proj, seq_map_key_proj=self.model.seq_map_key_proj,
            optimizer=self.optim, scheduler=self.scheduler, best_val=best_val, best_val_ref=best_val_ref,
            scaler=self.scaler, best_pair_acc=best_pair_acc, bad_epochs=bad_epochs, config=self.cfg.to_dict(),
            val_metrics=val_metrics, rng_state=capture_rng_state(),
        )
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
                return 1, float("inf"), float("inf"), 0.0, 0
            ckpt_path = Path(self.cfg.init_ckpt)
            
        if not ckpt_path.is_file():
            return 1, float("inf"), float("inf"), 0.0, 0
            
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
            return ckpt.get("epoch", 0) + 1, ckpt.get("best_val", float("inf")), ckpt.get("best_val_ref", float("inf")), ckpt.get("best_pair_acc", 0.0), ckpt.get("bad_epochs", 0)
        return 1, float("inf"), float("inf"), 0.0, 0

    def run(self):
        self._prepare_data()
        optim_groups = build_adamw_param_groups(self.model, self.cfg.training.weight_decay)
        if self.seq_map_log_temp is not None:
            optim_groups.append({"params": [self.seq_map_log_temp], "weight_decay": 0.0})
        self.optim = AdamW(optim_groups, lr=self.cfg.training.lr)
        updates_per_epoch = max(1, len(self.train_loader) // self.cfg.training.grad_accum_steps)
        total_steps = updates_per_epoch * self.cfg.epochs
        warmup_steps = self.cfg.training.warmup_steps if self.cfg.training.warmup_steps > 0 else int(self.cfg.training.warmup_ratio * total_steps)
        self.scheduler = get_lr_scheduler(self.optim, total_steps, warmup_steps, self.cfg.training.min_lr_ratio)

        start_ep, best_loss, best_loss_ref, best_acc, bad_epochs = self._load()

        self.cfg.save(self.out_dir / "config.json")
        write_hparams_bundle(self.out_dir, self.cfg.to_dict())
        print(f"[PretrainRunner] Starting training from epoch {start_ep}/{self.cfg.epochs}")

        for epoch in range(start_ep, self.cfg.epochs + 1):
            if self.cfg.freeze_encoder_epochs > 0:
                freeze = epoch <= self.cfg.freeze_encoder_epochs
                for p in self.model.protein_tower.parameters(): p.requires_grad = not freeze
                for p in self.model.dna_tower.parameters(): p.requires_grad = not freeze

            self.model.train()
            self.memory_bank.reset()
            self.ds_train.augment = self.cfg.training.augment

            train_metrics = {k: 0.0 for k in ["loss", "pos", "pair", "struct", "seqm", "nt", "pair_acc"]}
            train_pair_ids: list[int] = []
            train_margins: list[float] = []
            self.optim.zero_grad(set_to_none=True)

            prog = tqdm(self.train_loader, desc=f"Train E{epoch}", disable=self.cfg.disable_tqdm, dynamic_ncols=True)
            for step, batch in enumerate(prog):
                batch = _to_device(batch, self.device)
                teacher_out_a = None
                if self.ema_teacher is not None:
                    with torch.no_grad():
                        teacher_out_a = self.ema_teacher.model(
                            batch["anchor"], batch["anchor_seq"], batch["anchor_len"], batch["anchor_fold"],
                            return_attn=False, lock_scale=self.cfg.training.lock_feature_scale, esm_scale=self.cfg.training.esm_feature_scale
                        )
                try:
                    with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda" and self.cfg.training.use_amp)):
                        out_a = self.model(batch["anchor"], batch["anchor_seq"], batch["anchor_len"], batch["anchor_fold"], return_attn=True, lock_scale=self.cfg.training.lock_feature_scale, esm_scale=self.cfg.training.esm_feature_scale)
                        out_n = self.model(batch["negative"], batch["negative_seq"], batch["negative_len"], batch["negative_fold"], return_attn=False, lock_scale=self.cfg.training.lock_feature_scale, esm_scale=self.cfg.training.esm_feature_scale)
                        temp_override = None
                        if self.seq_map_log_temp is not None:
                            temp_override = self.seq_map_log_temp.exp().clamp(
                                min=self.cfg.training.seq_map_temp_min,
                                max=self.cfg.training.seq_map_temp_max,
                            )
                        losses = self.loss_combiner(out_a, out_n, batch, epoch, self.memory_bank, teacher_out_anchor=teacher_out_a, temp_override=temp_override)
                        loss = losses["loss"] / self.cfg.training.grad_accum_steps

                    if not math.isfinite(loss.item()):
                        print(f"\n[WARN] Non-finite loss at epoch {epoch} step {step}. Skipping batch.")
                        continue

                    self.scaler.scale(loss).backward()
                    if (step + 1) % self.cfg.training.grad_accum_steps == 0 or (step + 1) == len(self.train_loader):
                        if self.cfg.training.max_grad_norm > 0:
                            self.scaler.unscale_(self.optim)
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.training.max_grad_norm)
                        self.scaler.step(self.optim)
                        self.scaler.update()
                        self.scheduler.step()
                        if self.ema_teacher is not None:
                            self.ema_teacher.update(self.model)
                        self.optim.zero_grad(set_to_none=True)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() or "oom" in str(e).lower():
                        print(f"\n[WARN] CUDA OOM at epoch {epoch} step {step} (graphs too large). Skipping batch.")
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()
                            gc.collect()
                        self.optim.zero_grad(set_to_none=True)
                        continue
                    else:
                        raise e

                for k in train_metrics:
                    v = losses.get(k, 0.0)
                    train_metrics[k] += float(v.detach() if isinstance(v, torch.Tensor) else v)
                if self.cfg.training.enable_dynamic_hard_mining:
                    train_pair_ids.extend(batch["pair_row_ids"].detach().cpu().tolist())
                    train_margins.extend((out_a["compat_logits"] - out_n["compat_logits"]).detach().cpu().tolist())

                if (step + 1) % self.cfg.log_interval == 0:
                    prog.set_postfix(loss=f"{train_metrics['loss']/(step+1):.4f}", acc=f"{train_metrics['pair_acc']/(step+1):.4f}", lr=f"{self.scheduler.get_last_lr()[0]:.2e}")

            if self.cfg.training.enable_dynamic_hard_mining:
                self.ds_train.update_pair_difficulty(train_pair_ids, train_margins, momentum=self.cfg.training.hard_mining_momentum)

            train_den = max(1, len(self.train_loader))
            train_avg = {f"train_{k}": (train_metrics[k] / train_den) for k in train_metrics}

            # --- Validation ---
            self.model.eval()
            self.ds_val.augment = False
            val_metrics = {k: 0.0 for k in ["loss", "pos", "pair", "struct", "seqm", "nt", "pair_acc"]}
            all_types, all_margins = [], []

            with torch.no_grad():
                for batch in tqdm(self.val_loader, desc=f"Val E{epoch}", disable=self.cfg.disable_tqdm, dynamic_ncols=True):
                    batch = _to_device(batch, self.device)
                    teacher_out_a = None
                    
                    if self.ema_teacher is not None:
                        teacher_out_a = self.ema_teacher.model(
                            batch["anchor"], batch["anchor_seq"], batch["anchor_len"], batch["anchor_fold"], return_attn=False
                        )
                    with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda" and self.cfg.training.use_amp)):    
                        out_a = self.model(batch["anchor"], batch["anchor_seq"], batch["anchor_len"], batch["anchor_fold"], return_attn=True)
                        out_n = self.model(batch["negative"], batch["negative_seq"], batch["negative_len"], batch["negative_fold"], return_attn=False)
                        temp_override = None
                        if self.seq_map_log_temp is not None:
                            temp_override = self.seq_map_log_temp.exp().clamp(
                                min=self.cfg.training.seq_map_temp_min,
                                max=self.cfg.training.seq_map_temp_max,
                            )
                        losses = self.loss_combiner(out_a, out_n, batch, epoch, None, teacher_out_anchor=teacher_out_a, temp_override=temp_override)
                    for k in val_metrics:
                        v = losses.get(k, 0.0)
                        val_metrics[k] += float(v.detach() if isinstance(v, torch.Tensor) else v)
                    all_types.extend(batch["hard_negative_type"])
                    all_margins.extend((out_a["compat_logits"] - out_n["compat_logits"]).cpu().tolist())

            n_val = max(1, len(self.val_loader))
            for k in val_metrics: val_metrics[k] /= n_val

            type_acc = compute_pair_accuracy_by_type(all_types, all_margins)
            site_acc, hotspot_acc, shortcut_warn = compute_site_vs_hotspot_accuracy(type_acc)
            val_metrics["site_acc"] = site_acc
            val_metrics["hotspot_acc"] = hotspot_acc

            l_ref = val_metrics["pair"] + val_metrics["seqm"] + val_metrics["struct"] + val_metrics["nt"]
            val_metrics["loss_ref"] = l_ref

            print(f"[E{epoch}] Val Loss: {val_metrics['loss']:.4f} (ref: {l_ref:.4f}) | PairAcc: {val_metrics['pair_acc']:.4f} | Site: {site_acc:.4f} | Hotspot: {hotspot_acc:.4f}")
            if self.seq_map_log_temp is not None:
                print(f"[E{epoch}] SeqMapTemp: {float(self.seq_map_log_temp.exp().clamp(min=self.cfg.training.seq_map_temp_min, max=self.cfg.training.seq_map_temp_max).item()):.4f}")
            if shortcut_warn:
                print(f"[E{epoch}][WARN] Possible shortcut learning detected! (Hotspot >> Site)")

            is_best = False
            if self.cfg.selection_metric == "val_loss_ref" and l_ref < best_loss_ref - self.cfg.metric_min_delta:
                is_best = True
                best_loss_ref = l_ref
            elif self.cfg.selection_metric == "val_loss" and val_metrics["loss"] < best_loss - self.cfg.metric_min_delta:
                is_best = True
                best_loss = val_metrics["loss"]
            elif self.cfg.selection_metric == "val_pair_acc" and val_metrics["pair_acc"] > best_acc + self.cfg.metric_min_delta:
                is_best = True
                best_acc = val_metrics["pair_acc"]
            if is_best:
                bad_epochs = 0
            else:
                bad_epochs += 1

            self._save(epoch, best_loss, best_loss_ref, best_acc, bad_epochs, is_best, val_metrics)
            history_row = {
                "epoch": epoch,
                "lr": float(self.scheduler.get_last_lr()[0]),
                **train_avg,
                "val_loss": float(val_metrics["loss"]),
                "val_loss_ref": float(val_metrics["loss_ref"]),
                "val_pair_acc": float(val_metrics["pair_acc"]),
                "val_site_acc": float(val_metrics["site_acc"]),
                "val_hotspot_acc": float(val_metrics["hotspot_acc"]),
            }
            if self.seq_map_log_temp is not None:
                history_row["seq_map_temp"] = float(self.seq_map_log_temp.exp().clamp(min=self.cfg.training.seq_map_temp_min, max=self.cfg.training.seq_map_temp_max).item())
            history = upsert_history_row(self.out_dir, history_row)
            save_training_plots(
                self.out_dir,
                history,
                [
                    ("loss_curve.png", "Pretrain Loss", ["train_loss", "val_loss", "val_loss_ref"]),
                    ("accuracy_curve.png", "Pretrain Accuracy", ["train_pair_acc", "val_pair_acc", "val_site_acc", "val_hotspot_acc"]),
                    ("lr_temp_curve.png", "Pretrain LR / Temp", ["lr", "seq_map_temp"]),
                ],
            )

            if epoch >= self.cfg.early_stop_start and bad_epochs >= self.cfg.early_stop_patience:
                print(f"[PretrainRunner] Early stopping triggered after {epoch} epochs.")
                break

            if epoch % self.cfg.clear_cuda_cache_every == 0 and self.device.type == "cuda":
                torch.cuda.empty_cache()
                gc.collect()

        print("[PretrainRunner] Finished.")
