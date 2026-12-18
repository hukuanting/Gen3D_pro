from __future__ import annotations

import json
import math
from functools import partial
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from torch import amp
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..config.diffusion_config import DiffusionGeneratorTrainingConfig
from ..config.model_config import FinetuneRunConfig, PretrainRunConfig
from ..data.diffusion_generator_data import (
    DiffusionGeneratorDataset,
    collate_diffusion_generator,
    decode_diffusion_tokens,
)
from ..data.generator_data import clean_dna_sequence
from ..inference.predictor import AptamerPredictor
from ..models.diffusion_generator_model import SiteConditionedDiffusionGeneratorModel
from ..models.dual_tower import DualTowerModel
from ..utils.checkpoint import load_checkpoint, restore_models, save_checkpoint
from ..utils.ema import EMATeacher
from ..utils.generator_metrics import compute_sequence_metrics, summarize_scorer_outputs
from ..utils.seed import set_seed
from ..utils.training_artifacts import save_training_plots, upsert_history_row, write_hparams_bundle
from .scheduler import get_lr_scheduler


def _metadata_path(feature_dir: str | Path, explicit: str | Path | None = None) -> Path:
    if explicit and str(explicit).strip():
        return Path(explicit)
    return Path(feature_dir) / "metadata.parquet"


def _resolve_graph_path(row: pd.Series, root: Path) -> str:
    raw = str(row.get("graph_path", "") or "").strip()
    if raw and raw not in {".", "./", ".\\"}:
        direct = Path(raw)
        candidates = [direct]
        if not direct.is_absolute():
            candidates.append(root / direct)
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    sample_id = str(row.get("sample_id", "") or "").strip()
    if sample_id:
        local = root / "graphs" / f"{sample_id}.pt"
        if local.is_file():
            return str(local)
    return ""


def build_diffusion_generator_metadata(cfg: DiffusionGeneratorTrainingConfig, epoch: int | None = None) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    fin_meta_path = _metadata_path(cfg.feature_dir, cfg.metadata_path)
    if fin_meta_path.exists():
        fin = pd.read_parquet(fin_meta_path).copy()
        if bool(cfg.exclude_blind_hotspots) and "is_blind_hotspot" in fin.columns:
            fin = fin[fin["is_blind_hotspot"].fillna(0).astype(int).eq(0)].copy()
        fin["source"] = "finetune"
        fin["source_weight"] = float(cfg.finetune_source_weight)
        fin["_resolved_graph_path"] = fin.apply(lambda r: _resolve_graph_path(r, fin_meta_path.parent), axis=1)
        frames.append(fin)

    include_pretrain = bool(cfg.include_pretrain_graphs)
    if epoch is not None and int(cfg.finetune_only_last_epochs) > 0:
        include_pretrain = epoch <= max(0, int(cfg.epochs) - int(cfg.finetune_only_last_epochs))

    if include_pretrain:
        pre_meta_path = _metadata_path(cfg.pretrain_feature_dir, cfg.pretrain_metadata_path)
        if pre_meta_path.exists():
            pre = pd.read_parquet(pre_meta_path).copy()
            if bool(cfg.exclude_blind_hotspots) and "is_blind_hotspot" in pre.columns:
                pre = pre[pre["is_blind_hotspot"].fillna(0).astype(int).eq(0)].copy()
            if "dna_sequence" in pre.columns:
                pre = pre[pre["dna_sequence"].astype(str).ne("")].copy()
                pre["aptamer_sequence_model"] = pre["dna_sequence"].astype(str)
            if "record_id" not in pre.columns:
                pre["record_id"] = pre["sample_id"].astype(str) if "sample_id" in pre.columns else ""
            pre["source"] = "pretrain"
            total_epochs = max(1, int(cfg.epochs))
            start_weight = float(cfg.pretrain_source_weight)
            final_weight = float(cfg.pretrain_source_weight_final)
            if epoch is None or total_epochs <= 1:
                current_weight = start_weight
            else:
                progress = float(max(0, epoch - 1)) / float(max(1, total_epochs - 1))
                current_weight = start_weight + (final_weight - start_weight) * progress
            pre["source_weight"] = current_weight
            pre["_resolved_graph_path"] = pre.apply(lambda r: _resolve_graph_path(r, pre_meta_path.parent), axis=1)
            pre = pre[pre["_resolved_graph_path"].astype(str).ne("")].copy()
            if int(cfg.max_pretrain_rows) > 0 and len(pre) > int(cfg.max_pretrain_rows):
                pre = pre.sample(n=int(cfg.max_pretrain_rows), random_state=int(cfg.seed)).copy()
            elif int(cfg.max_pretrain_rows) == 0 and frames:
                max_pre = len(frames[0]) * int(cfg.pretrain_max_ratio)
                if max_pre > 0 and len(pre) > max_pre:
                    pre = pre.sample(n=max_pre, random_state=int(cfg.seed)).copy()
            frames.append(pre)

    if not frames:
        raise FileNotFoundError("No diffusion generator metadata sources found.")
    merged = pd.concat(frames, ignore_index=True, sort=False)
    merged = merged[merged["_resolved_graph_path"].astype(str).ne("")].copy()
    return merged.reset_index(drop=True)


def _sequence_column(df: pd.DataFrame) -> str:
    if "aptamer_sequence_model" in df.columns:
        return "aptamer_sequence_model"
    if "dna_sequence" in df.columns:
        return "dna_sequence"
    raise KeyError("metadata requires aptamer_sequence_model or dna_sequence")


def split_finetune_metadata_for_generator(
    df: pd.DataFrame,
    validation_fraction: float = 0.10,
    split_on: str = "sequence",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split validation by biological key, not by row, to avoid duplicate-sequence leakage."""
    if len(df) < 2:
        raise RuntimeError("Diffusion generator requires at least 2 finetune rows for validation split.")
    frac = min(max(float(validation_fraction), 0.01), 0.50)
    work = df.copy()
    split_key = str(split_on or "sequence")
    if split_key == "sequence":
        seq_col = _sequence_column(work)
        keys = work[seq_col].map(lambda value: clean_dna_sequence(str(value)))
    elif split_key in work.columns:
        keys = work[split_key].astype(str)
    else:
        keys = work[_sequence_column(work)].map(lambda value: clean_dna_sequence(str(value)))

    unique_keys = pd.Series(keys.dropna().astype(str).unique())
    if len(unique_keys) < 2:
        val = work.sample(frac=frac, random_state=int(seed)).copy()
        train = work.drop(index=val.index).copy()
    else:
        n_val = max(1, int(round(len(unique_keys) * frac)))
        n_val = min(n_val, len(unique_keys) - 1)
        val_keys = set(unique_keys.sample(n=n_val, random_state=int(seed)).astype(str).tolist())
        val_mask = keys.astype(str).isin(val_keys)
        val = work.loc[val_mask].copy()
        train = work.loc[~val_mask].copy()
    if len(train) == 0 or len(val) == 0:
        val = work.sample(n=1, random_state=int(seed)).copy()
        train = work.drop(index=val.index).copy()
    return train.reset_index(drop=True), val.reset_index(drop=True)


class FrozenDiffusionSiteEncoder(torch.nn.Module):
    def __init__(self, checkpoint_path: str | Path, device: torch.device):
        super().__init__()
        ckpt = load_checkpoint(checkpoint_path, device)
        if not ckpt or "config" not in ckpt:
            raise ValueError(f"Could not load scorer checkpoint for site encoding: {checkpoint_path}")
        cfg_dict = ckpt["config"]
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
        for param in self.model.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def encode_dense(self, graph_batch: dict, max_nodes: int) -> tuple[torch.Tensor, torch.Tensor]:
        device = next(self.model.parameters()).device
        batch = {k: v.to(device) for k, v in graph_batch.items()}
        return self.model.protein_tower.encode_dense(
            x_lock=batch["x_lock"],
            x_esm=batch["x_esm"],
            pos=batch["pos"],
            edge_index=batch["edge_index"],
            edge_attr=batch["edge_attr"],
            batch=batch["batch"],
            max_nodes=int(max_nodes),
        )


class DiffusionGeneratorTrainer:
    def __init__(self, cfg: DiffusionGeneratorTrainingConfig, device: str = "cuda"):
        set_seed(int(cfg.seed))
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else device)
        self.cfg = cfg
        self.model = SiteConditionedDiffusionGeneratorModel(cfg.diffusion).to(self.device)
        self.optim = torch.optim.AdamW(self.model.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))
        self.scheduler = None
        self.scaler = amp.GradScaler("cuda", enabled=(self.device.type == "cuda" and bool(cfg.use_amp)))
        self.ema_model = EMATeacher(self.model, decay=float(cfg.ema_decay)).to(self.device) if bool(cfg.use_ema) else None
        self.site_encoder: Optional[FrozenDiffusionSiteEncoder] = None
        if str(cfg.conditioning_mode) == "frozen_scorer":
            ckpt = str(cfg.site_encoder_ckpt or cfg.scorer_ckpt or "").strip()
            if not ckpt:
                raise ValueError("Diffusion conditioning_mode='frozen_scorer' requires site_encoder_ckpt or scorer_ckpt.")
            self.site_encoder = FrozenDiffusionSiteEncoder(ckpt, self.device)
        self.scorer = None
        if str(cfg.scorer_ckpt).strip() and Path(cfg.scorer_ckpt).exists():
            self.scorer = AptamerPredictor(cfg.scorer_ckpt, device=str(self.device))

    def _save_config(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(self.cfg.to_dict(), indent=2), encoding="utf-8")
        write_hparams_bundle(out_dir, self.cfg.to_dict())

    def _load_state(self, path: str | Path, restore_optimizer: bool = False) -> tuple[int, float, int]:
        ckpt = load_checkpoint(path, self.device)
        if not ckpt:
            return 1, float("inf"), 0
        state = ckpt.get("diffusion_state_dict") or ckpt.get("model_state_dict") or ckpt.get("state_dict")
        if state is None:
            raise ValueError(f"Diffusion checkpoint has no model state: {path}")
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        print(f"[DiffusionGenerator] Loaded {path} missing={len(missing)} unexpected={len(unexpected)}")
        if restore_optimizer:
            if "optimizer_state_dict" in ckpt:
                self.optim.load_state_dict(ckpt["optimizer_state_dict"])
            if self.scheduler is not None and "scheduler_state_dict" in ckpt:
                self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in ckpt:
                self.scaler.load_state_dict(ckpt["scaler_state_dict"])
            if self.ema_model is not None and "ema_state_dict" in ckpt:
                self.ema_model.load_state_dict(ckpt["ema_state_dict"])
            return int(ckpt.get("epoch", 0)) + 1, float(ckpt.get("best_val", float("inf"))), int(ckpt.get("bad_epochs", 0))
        return 1, float("inf"), 0

    def _restore_checkpoint_if_needed(self, out_dir: Path) -> tuple[int, float, int]:
        if bool(self.cfg.resume):
            latest = out_dir / "latest.pt"
            if latest.exists():
                return self._load_state(latest, restore_optimizer=True)
        if str(self.cfg.init_ckpt).strip():
            self._load_state(self.cfg.init_ckpt, restore_optimizer=False)
        return 1, float("inf"), 0

    def _save_checkpoint(self, out_dir: Path, epoch: int, best_val: float, bad_epochs: int, val_metrics: dict) -> dict:
        payload = {
            "epoch": int(epoch),
            "diffusion_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optim.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler_state_dict": self.scaler.state_dict(),
            "best_val": float(best_val),
            "bad_epochs": int(bad_epochs),
            "config": self.cfg.to_dict(),
            "val_metrics": val_metrics,
        }
        if self.ema_model is not None:
            payload["ema_state_dict"] = self.ema_model.state_dict()
        save_checkpoint(out_dir / "latest.pt", payload)
        return payload

    def _current_t_max(self, epoch: int) -> int:
        full = max(0, int(self.cfg.diffusion.num_diffusion_steps) - 1)
        warmup = max(0, int(self.cfg.curriculum_warmup_epochs))
        if warmup <= 1:
            return full
        start_frac = min(max(float(self.cfg.curriculum_start_t_frac), 0.05), 1.0)
        progress = min(1.0, max(0.0, float(epoch - 1) / float(warmup - 1)))
        frac = start_frac + (1.0 - start_frac) * progress
        return min(full, max(0, int(round(full * frac))))

    def _pretrain_weight_for_epoch(self, epoch: int) -> float:
        total = max(1, int(self.cfg.epochs))
        progress = min(1.0, max(0.0, float(epoch - 1) / float(max(1, total - 1))))
        start = float(self.cfg.pretrain_source_weight)
        final = float(self.cfg.pretrain_source_weight_final)
        return start + (final - start) * progress

    def _refresh_source_weights(self, dataset: DiffusionGeneratorDataset, epoch: int) -> float:
        current = self._pretrain_weight_for_epoch(epoch)
        if "source" in dataset.df.columns and "source_weight" in dataset.df.columns:
            source = dataset.df["source"].astype(str)
            dataset.df.loc[source.eq("pretrain"), "source_weight"] = current
            dataset.df.loc[source.eq("finetune"), "source_weight"] = float(self.cfg.finetune_source_weight)
        return current

    def _augment_raw_site(self, raw_site: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if not bool(self.cfg.augment_condition):
            return raw_site
        out = {k: v.clone() for k, v in raw_site.items()}
        feat_drop = float(self.cfg.raw_feature_dropout_prob)
        if feat_drop > 0.0 and out.get("x_esm") is not None and out["x_esm"].numel() > 0:
            keep = torch.rand_like(out["x_esm"]) >= feat_drop
            out["x_esm"] = out["x_esm"] * keep.to(out["x_esm"].dtype)
        coord_std = float(self.cfg.raw_coord_noise_std)
        if coord_std > 0.0 and out.get("pos") is not None:
            mask = out["node_mask"].unsqueeze(-1).to(out["pos"].dtype)
            out["pos"] = out["pos"] + torch.randn_like(out["pos"]) * coord_std * mask
        return out

    def _augment_site_embedding(
        self,
        site_emb: torch.Tensor,
        site_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not bool(self.cfg.augment_condition):
            return site_emb, site_mask
        out_emb = site_emb
        out_mask = site_mask
        noise_std = float(self.cfg.site_embedding_noise_std)
        if noise_std > 0.0:
            out_emb = out_emb + torch.randn_like(out_emb) * noise_std
        node_drop = float(self.cfg.site_node_dropout_prob)
        if node_drop > 0.0 and site_mask.size(1) > 1:
            keep = (torch.rand(site_mask.shape, device=site_mask.device) >= node_drop) | ~site_mask.bool()
            keep[:, 0] = True
            out_mask = site_mask.bool() & keep
        return out_emb, out_mask

    def _encode_condition(self, batch: dict, train: bool = False) -> tuple[torch.Tensor | None, torch.Tensor | None, dict | None]:
        if str(self.cfg.conditioning_mode) == "frozen_scorer":
            if self.site_encoder is None:
                raise RuntimeError("Frozen site encoder is not initialized.")
            site_emb, site_mask = self.site_encoder.encode_dense(
                batch["graph"],
                max_nodes=int(self.cfg.diffusion.site_max_nodes),
            )
            if train:
                site_emb, site_mask = self._augment_site_embedding(site_emb, site_mask)
            return site_emb, site_mask, None
        raw_site = {k: v.to(self.device) for k, v in batch["raw_site"].items()}
        if train:
            raw_site = self._augment_raw_site(raw_site)
        return None, None, raw_site

    def _to_device_batch(self, batch: dict) -> dict:
        moved = dict(batch)
        moved["tokens"] = batch["tokens"].to(self.device)
        moved["token_mask"] = batch["token_mask"].to(self.device)
        moved["length_bin"] = batch["length_bin"].to(self.device)
        moved["sample_weight"] = batch["sample_weight"].to(self.device)
        if "graph" in batch:
            moved["graph"] = {k: v.to(self.device) for k, v in batch["graph"].items()}
        return moved

    def _run_loader(self, loader: DataLoader, train: bool, epoch: int) -> dict:
        self.model.train(mode=train)
        total_loss = 0.0
        total_acc = 0.0
        total_corrupt = 0.0
        total_batches = 0
        grad_norm_sum = 0.0
        grad_norm_steps = 0
        skipped_steps = 0
        total_t_max = 0.0
        t_max = self._current_t_max(epoch) if train else int(self.cfg.diffusion.num_diffusion_steps) - 1
        desc = f"{'Train' if train else 'Val'} DIFF E{epoch}"
        if train:
            self.optim.zero_grad(set_to_none=True)
        for step, raw_batch in enumerate(tqdm(loader, desc=desc, disable=bool(self.cfg.disable_tqdm), dynamic_ncols=True), start=1):
            batch = self._to_device_batch(raw_batch)
            with amp.autocast("cuda", enabled=(self.device.type == "cuda" and bool(self.cfg.use_amp))):
                site_emb, site_mask, raw_site = self._encode_condition(batch, train=train)
                loss, metrics = self.model.denoising_loss(
                    clean_tokens=batch["tokens"],
                    token_mask=batch["token_mask"],
                    site_emb=site_emb,
                    site_mask=site_mask,
                    raw_site=raw_site,
                    length_bin=batch["length_bin"],
                    sample_weight=batch["sample_weight"],
                    conditioning_dropout_prob=float(self.cfg.diffusion.conditioning_dropout_prob),
                    t_max=t_max,
                )
            if train and not torch.isfinite(loss):
                self.optim.zero_grad(set_to_none=True)
                skipped_steps += 1
                continue
            total_loss += float(loss.detach())
            total_acc += float(metrics.get("token_acc", 0.0))
            total_corrupt += float(metrics.get("corrupt_frac", 0.0))
            total_t_max += float(metrics.get("t_max", 0.0))
            total_batches += 1
            if train:
                scaled_loss = loss / max(1, int(self.cfg.grad_accum_steps))
                self.scaler.scale(scaled_loss).backward()
                if step % max(1, int(self.cfg.grad_accum_steps)) == 0 or step == len(loader):
                    self.scaler.unscale_(self.optim)
                    norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.cfg.max_grad_norm))
                    if torch.isfinite(norm):
                        self.scaler.step(self.optim)
                        self.scaler.update()
                        if self.scheduler is not None:
                            self.scheduler.step()
                        if self.ema_model is not None:
                            self.ema_model.update(self.model)
                        grad_norm_sum += float(norm.detach().cpu())
                        grad_norm_steps += 1
                    else:
                        skipped_steps += 1
                        self.scaler.update()
                    self.optim.zero_grad(set_to_none=True)
        denom = max(1, total_batches)
        return {
            "loss": total_loss / denom,
            "token_acc": total_acc / denom,
            "corrupt_frac": total_corrupt / denom,
            "t_max": total_t_max / denom,
            "t_cap": float(t_max),
            "grad_norm": grad_norm_sum / max(1, grad_norm_steps),
            "skipped_steps": skipped_steps,
        }

    @torch.no_grad()
    def _validation_generation_metrics(
        self,
        loader: DataLoader | None,
        model: SiteConditionedDiffusionGeneratorModel | None = None,
    ) -> dict:
        if loader is None:
            return compute_sequence_metrics([], min_len=int(self.cfg.min_seq_len), max_len=int(self.cfg.max_seq_len), allow_n=False)
        eval_model = model or self.model
        eval_model.eval()
        generated: list[str] = []
        scorer_rows: list[dict] = []
        remaining = max(1, int(self.cfg.validation_max_sites))
        for raw_batch in loader:
            if remaining <= 0:
                break
            batch = self._to_device_batch(raw_batch)
            take = min(int(batch["tokens"].size(0)), remaining)
            site_emb, site_mask, raw_site = self._encode_condition(batch, train=False)
            if site_emb is not None:
                site_emb = site_emb[:take]
            if site_mask is not None:
                site_mask = site_mask[:take]
            if raw_site is not None:
                raw_site = {k: v[:take] for k, v in raw_site.items()}
            lengths = batch["token_mask"][:take].sum(dim=1).clamp(min=1)
            toks = eval_model.sample(
                lengths=lengths,
                site_emb=site_emb,
                site_mask=site_mask,
                raw_site=raw_site,
                length_bin=batch["length_bin"][:take],
                temperature=float(self.cfg.validation_temperature),
                guidance_scale=float(self.cfg.validation_guidance_scale),
                allow_n=False,
            )
            seqs = [decode_diffusion_tokens(row) for row in toks]
            generated.extend(seqs)
            if self.scorer is not None:
                for graph, seq in zip(batch["graphs"][:take] if "graphs" in batch else raw_batch["graphs"][:take], seqs):
                    if seq:
                        scorer_rows.extend(self.scorer.predict(graph, [seq], batch_size=1))
            remaining -= take
        metrics = compute_sequence_metrics(
            generated[: max(1, int(self.cfg.validation_num_generate))],
            min_len=int(self.cfg.min_seq_len),
            max_len=int(self.cfg.max_seq_len),
            allow_n=False,
        )
        if scorer_rows:
            metrics.update(summarize_scorer_outputs(scorer_rows))
        return metrics

    @staticmethod
    def _selection_score(cfg: DiffusionGeneratorTrainingConfig, metrics: dict) -> float:
        if str(cfg.selection_metric) == "loss":
            return float(metrics.get("loss", float("inf")))
        if str(cfg.selection_metric) == "validity":
            return -float(metrics.get("seq_validity", 0.0))
        if str(cfg.selection_metric) == "compat":
            return -float(metrics.get("scorer_compat_mean", 0.0))
        return (
            float(cfg.selection_weight_loss) * float(metrics.get("loss", 0.0))
            - float(cfg.selection_weight_validity) * float(metrics.get("seq_validity", 0.0))
            - float(cfg.selection_weight_compat) * float(metrics.get("scorer_compat_mean", 0.0))
        )

    def run(self) -> None:
        out_dir = Path(self.cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self._save_config(out_dir)

        fin_cfg = DiffusionGeneratorTrainingConfig.from_dict({**self.cfg.to_dict(), "include_pretrain_graphs": False})
        fin = build_diffusion_generator_metadata(fin_cfg)
        fin_train, fin_val = split_finetune_metadata_for_generator(
            fin,
            validation_fraction=float(self.cfg.validation_fraction),
            split_on=str(self.cfg.validation_split_on),
            seed=int(self.cfg.seed),
        )

        pre_cfg = DiffusionGeneratorTrainingConfig.from_dict({**self.cfg.to_dict(), "include_pretrain_graphs": True})
        train_meta = fin_train
        if bool(self.cfg.include_pretrain_graphs):
            all_meta = build_diffusion_generator_metadata(pre_cfg)
            pre = all_meta[all_meta["source"].astype(str).eq("pretrain")].copy()
            if len(pre):
                train_meta = pd.concat([train_meta, pre], ignore_index=True, sort=False)

        train_ds_mixed = DiffusionGeneratorDataset(
            train_meta,
            self.cfg.min_seq_len,
            self.cfg.max_seq_len,
            max_rows=int(self.cfg.max_train_rows),
            seed=self.cfg.seed,
        )
        train_ds_finetune = DiffusionGeneratorDataset(
            fin_train,
            self.cfg.min_seq_len,
            self.cfg.max_seq_len,
            max_rows=int(self.cfg.max_train_rows),
            seed=self.cfg.seed,
        )
        val_ds = DiffusionGeneratorDataset(
            fin_val,
            self.cfg.min_seq_len,
            self.cfg.max_seq_len,
            max_rows=int(self.cfg.max_val_rows),
            seed=self.cfg.seed,
        )
        include_graph = str(self.cfg.conditioning_mode) == "frozen_scorer" or self.scorer is not None
        include_raw_site = str(self.cfg.conditioning_mode) == "raw_site"
        collate = partial(
            collate_diffusion_generator,
            site_max_nodes=int(self.cfg.diffusion.site_max_nodes),
            include_graph=include_graph,
            include_raw_site=include_raw_site,
            keep_graphs=self.scorer is not None,
        )
        loader_kwargs = {
            "batch_size": int(self.cfg.batch_size),
            "num_workers": int(self.cfg.num_workers),
            "collate_fn": collate,
            "pin_memory": bool(self.cfg.pin_memory and self.device.type == "cuda"),
        }
        if int(self.cfg.num_workers) > 0:
            loader_kwargs["persistent_workers"] = bool(self.cfg.persistent_workers)
            loader_kwargs["prefetch_factor"] = max(1, int(self.cfg.prefetch_factor))
        train_loader_mixed = DataLoader(train_ds_mixed, shuffle=True, **loader_kwargs)
        train_loader_finetune = DataLoader(train_ds_finetune, shuffle=True, **loader_kwargs)
        val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

        total_steps = max(
            1,
            max(len(train_loader_mixed), len(train_loader_finetune))
            * max(1, int(self.cfg.epochs))
            // max(1, int(self.cfg.grad_accum_steps)),
        )
        warmup_steps = int(round(total_steps * float(self.cfg.warmup_ratio)))
        self.scheduler = get_lr_scheduler(
            self.optim,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            min_lr_ratio=float(self.cfg.min_lr_ratio),
        )
        start_epoch, best_val, bad_epochs = self._restore_checkpoint_if_needed(out_dir)

        for epoch in range(start_epoch, int(self.cfg.epochs) + 1):
            finetune_only = int(self.cfg.finetune_only_last_epochs) > 0 and epoch > (int(self.cfg.epochs) - int(self.cfg.finetune_only_last_epochs))
            pretrain_weight = self._refresh_source_weights(train_ds_mixed, epoch)
            train_loader = train_loader_finetune if finetune_only else train_loader_mixed
            train_m = self._run_loader(train_loader, train=True, epoch=epoch)
            val_m = self._run_loader(val_loader, train=False, epoch=epoch)
            gen_model = self.ema_model.model if self.ema_model is not None else self.model
            val_m.update(self._validation_generation_metrics(val_loader, model=gen_model))
            row = {
                "epoch": epoch,
                "train_loss": float(train_m["loss"]),
                "val_loss": float(val_m["loss"]),
                "train_token_acc": float(train_m["token_acc"]),
                "val_token_acc": float(val_m["token_acc"]),
                "val_corrupt_frac": float(val_m["corrupt_frac"]),
                "train_t_max": float(train_m.get("t_max", 0.0)),
                "curriculum_t_cap": float(train_m.get("t_cap", 0.0)),
                "pretrain_source_weight": float(pretrain_weight),
                "finetune_only": int(finetune_only),
                "seq_validity": float(val_m.get("seq_validity", 0.0)),
                "seq_unique_frac": float(val_m.get("seq_unique_frac", 0.0)),
                "seq_distinct_1": float(val_m.get("seq_distinct_1", 0.0)),
                "seq_distinct_2": float(val_m.get("seq_distinct_2", 0.0)),
                "scorer_compat_mean": float(val_m.get("scorer_compat_mean", 0.0)),
                "grad_norm": float(train_m.get("grad_norm", 0.0)),
                "skipped_steps": int(train_m.get("skipped_steps", 0)),
                "lr": float(self.optim.param_groups[0]["lr"]),
            }
            current_score = self._selection_score(self.cfg, {"loss": row["val_loss"], **val_m})
            is_best = current_score < best_val
            if is_best:
                best_val = float(current_score)
                bad_epochs = 0
            else:
                bad_epochs += 1
            payload = self._save_checkpoint(out_dir, epoch, best_val, bad_epochs, val_m)
            if is_best:
                save_checkpoint(out_dir / "best.pt", payload)
                if self.ema_model is not None:
                    ema_payload = dict(payload)
                    ema_payload["diffusion_state_dict"] = self.ema_model.state_dict()
                    save_checkpoint(out_dir / "best_ema.pt", ema_payload)
                (out_dir / "best_metrics.json").write_text(json.dumps(val_m, indent=2), encoding="utf-8")
            history = upsert_history_row(out_dir, row)
            save_training_plots(
                out_dir,
                history,
                [
                    ("loss_curve.png", "Diffusion Generator Loss", ["train_loss", "val_loss"]),
                    ("token_acc_curve.png", "Diffusion Token Accuracy", ["train_token_acc", "val_token_acc"]),
                    ("sequence_curve.png", "Diffusion Sequence Metrics", ["seq_validity", "seq_unique_frac", "seq_distinct_1", "seq_distinct_2"]),
                    ("scorer_curve.png", "Diffusion Scorer Metrics", ["scorer_compat_mean"]),
                    ("lr_curve.png", "Diffusion LR", ["lr"]),
                ],
            )
            if epoch >= int(self.cfg.early_stop_start) and bad_epochs >= int(self.cfg.early_stop_patience):
                print(f"[DiffusionGenerator] Early stopping at epoch {epoch}.")
                break
