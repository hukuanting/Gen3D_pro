"""
model_config.py
===============
Dataclass-based configuration for all model and training components.

Design principles:
- Every hyperparameter has a sensible default that reflects the plan.
- Configs are composable: PretrainRunConfig / FinetuneRunConfig aggregate sub-configs.
- All values are plain Python types so they can be serialized to JSON trivially.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
from typing import List, Literal, Optional


# ---------------------------------------------------------------------------
# Protein Tower
# ---------------------------------------------------------------------------

@dataclass
class ProteinTowerConfig:
    """E(n)-equivariant GNN backbone for protein site encoding."""

    # Input dims — auto-detected from data at runtime; set here for reference.
    lock_feature_dim: int = 33        # x_lock dimensionality
    esm_feature_dim: int = 64        # x_esm dimensionality (already projected)
    esm_proj_dim: int = 64           # project esm → this dim before gating
    edge_dim: int = 45               # edge_attr dimensionality

    # Gating: learnable scalar that weights ESM contribution.
    # ESM is now projected to 64d (was 640d), so we can allow full signal.
    esm_gate_init: float = 0.5       # initial gate value (was 0.1 when ESM=640d)
    esm_gate_max: float = 1.0        # max gate value (was 0.25 when ESM=640d)

    # GNN backbone
    hidden_dim: int = 256
    num_layers: int = 4
    coord_weight: float = 1.0        # weight on equivariant coordinate update
    dropout: float = 0.1


# ---------------------------------------------------------------------------
# DNA Tower
# ---------------------------------------------------------------------------

@dataclass
class DNATowerConfig:
    """Bidirectional Transformer encoder for aptamer DNA sequences.

    Key decisions (from implementation plan):
    - Bidirectional: no causal mask; full context for matching mode.
    - Sinusoidal PE: generalizes to any length ≥1 without extra parameters.
    - Works for sequences <15nt and >80nt without special handling.
    """

    vocab_size: int = 6              # PAD=0, A=1, C=2, G=3, T=4, N=5
    embed_dim: int = 64              # token embedding dimension
    hidden_dim: int = 64             # transformer hidden dim (= embed_dim here)
    num_layers: int = 4
    num_heads: int = 4               # must divide hidden_dim evenly
    dim_feedforward: int = 256       # transformer FFN dimension
    dropout: float = 0.1
    max_seq_len: int = 512           # sinusoidal PE length buffer (no hard cap on input)

    # Folding features auxiliary pathway
    fold_feat_dim: int = 20          # set at runtime from actual fold feature count
    fold_proj_dim: int = 16          # project fold features → this dim

    @property
    def out_dim(self) -> int:
        """Output dimension of the encoder (before aux features)."""
        return self.hidden_dim + (self.fold_proj_dim if self.fold_feat_dim > 0 else 0)


# ---------------------------------------------------------------------------
# Heads
# ---------------------------------------------------------------------------

@dataclass
class HeadConfig:
    """Configuration for all supervision heads."""

    # Compatibility head (site × dna → scalar logit)
    compat_hidden_dim: int = 256        # same as protein hidden_dim
    compat_dropout: float = 0.15

    # KD regression head
    kd_hidden_dim: int = 128
    kd_dropout: float = 0.15

    # Structure proxy head
    struct_hidden_dim: int = 128
    struct_out_dim: int = 6             # matches number of STRUCT_PROXY_COLS
    struct_dropout: float = 0.15

    # Seq-map contrastive projection
    seq_map_dim: int = 128


# ---------------------------------------------------------------------------
# Training / Loss Configuration
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    """Loss weights and training hyperparameters shared between stages."""

    # Loss weights
    lambda_rank: float = 1.0
    lambda_aff: float = 0.35
    lambda_aff_rank: float = 0.5
    lambda_seq_map: float = 0.25
    lambda_struct: float = 0.15
    lambda_nt_attn: float = 0.05
    lambda_kd: float = 0.5
    lambda_inbatch: float = 0.5
    lambda_pos_bce: float = 0.5
    lambda_embed_norm: float = 0.02
    lambda_transfer_distill: float = 0.10
    lambda_rdrop: float = 0.0
    embed_norm_target: float = 1.0

    # Ranking loss
    rank_loss: Literal["softplus", "hinge"] = "softplus"
    margin_start: float = 0.08
    margin_end: float = 0.25
    margin_warm_epochs: int = 25
    margin_adapt_by_hardness: float = 0.5
    margin_floor_ratio: float = 0.35
    aff_margin: float = 0.03
    label_smoothing: float = 0.02
    neg_target_alpha: float = 0.25
    neg_target_max: float = 0.40

    # Hardness curriculum
    hardness_weight: float = 0.6
    hardness_warm_epochs: int = 20

    # InfoNCE temperature
    seq_map_temp: float = 0.07
    seq_map_temp_min: float = 0.04
    seq_map_temp_max: float = 0.20
    temp_anneal_epochs: int = 30
    learnable_seq_map_temp: bool = True
    memory_bank_size: int = 256
    use_ema_teacher: bool = True
    ema_decay: float = 0.995

    # Optimization
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.01
    warmup_steps: int = 0           # if >0, overrides warmup_ratio
    min_lr_ratio: float = 0.1
    max_grad_norm: float = 1.0
    grad_accum_steps: int = 2
    use_amp: bool = False

    # Data
    batch_size: int = 8             # pretrain default
    val_split: float = 0.10
    seed: int = 42
    num_workers: int = 8
    prefetch_factor: int = 4
    graph_cache_size: int = 4096

    # Input scaling
    lock_feature_scale: float = 1.0
    esm_feature_scale: float = 1.0   # no longer need heavy downscaling

    # Augmentation
    augment: bool = True
    aug_lock_noise_std: float = 0.01
    aug_esm_dropout: float = 0.05
    aug_edge_dropout: float = 0.03
    aug_so3_rotate_prob: float = 0.5
    aug_so3_cutoff: float = 10.0

    # Sampler
    weighted_sampler: bool = True
    type_boost_strict: float = 1.5
    type_boost_relaxed: float = 1.2
    type_boost_decoy: float = 1.0
    sampler_base_weight: float = 1.0
    sampler_score_alpha: float = 1.5
    enable_dynamic_hard_mining: bool = True
    hard_mining_momentum: float = 0.8


# ---------------------------------------------------------------------------
# Run-level configs (compose the sub-configs above)
# ---------------------------------------------------------------------------

@dataclass
class PretrainRunConfig:
    """Full configuration for a pretrain run."""

    protein: ProteinTowerConfig = field(default_factory=ProteinTowerConfig)
    dna: DNATowerConfig = field(default_factory=DNATowerConfig)
    heads: HeadConfig = field(default_factory=HeadConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    # Data paths — resolved at runtime
    graph_root: str = "03_training_data/pretrain/graphs"
    metadata_path: str = "03_training_data/pretrain/metadata.parquet"
    pair_file: str = "03_training_data/pretrain/negatives/hard_negative_pairs.parquet"
    nt_supervision_path: str = "03_training_data/pretrain/nt_supervision.parquet"
    output_dir: str = "05_model_output/checkpoints/pretrain"

    # Run control
    epochs: int = 60
    sample_mode: Literal["anchor", "pair"] = "anchor"
    negatives_per_anchor_per_epoch: int = 1
    max_pairs: int = 0
    group_split: bool = True
    freeze_encoder_epochs: int = 0
    selection_metric: Literal["val_pair_acc", "val_loss_ref", "val_loss"] = "val_loss_ref"
    metric_min_delta: float = 1e-4
    early_stop_patience: int = 15
    early_stop_start: int = 5
    log_interval: int = 200
    disable_tqdm: bool = False
    clear_cuda_cache_every: int = 1
    resume: bool = False
    init_ckpt: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "PretrainRunConfig":
        cfg = cls()
        cfg.protein = ProteinTowerConfig(**d.get("protein", {}))
        cfg.dna = DNATowerConfig(**d.get("dna", {}))
        cfg.heads = HeadConfig(**d.get("heads", {}))
        cfg.training = TrainingConfig(**d.get("training", {}))
        for k, v in d.items():
            if k not in {"protein", "dna", "heads", "training"}:
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        return cfg


@dataclass
class FinetuneRunConfig:
    """Full configuration for a finetune run."""

    protein: ProteinTowerConfig = field(default_factory=ProteinTowerConfig)
    dna: DNATowerConfig = field(default_factory=DNATowerConfig)
    heads: HeadConfig = field(default_factory=HeadConfig)
    training: TrainingConfig = field(default_factory=lambda: TrainingConfig(
        lr=2e-5,
        weight_decay=5e-4,
        warmup_ratio=0.03,
        batch_size=12,
        grad_accum_steps=1,
        lambda_rank=1.0,
        lambda_seq_map=0.15,
        lambda_struct=0.15,
        lambda_nt_attn=0.05,
        lambda_kd=0.5,
        lambda_inbatch=0.2,
        lambda_pos_bce=0.5,
        augment=True,
        aug_lock_noise_std=0.02,
        aug_esm_dropout=0.15,
        aug_edge_dropout=0.08,
    ))

    # Data paths
    feature_dir: str = "03_training_data/finetune"
    metadata_path: str = ""          # defaults to feature_dir/metadata.parquet
    pair_file: str = ""              # defaults to feature_dir/negatives/hard_negative_pairs.parquet
    negative_samples_path: str = ""  # defaults to feature_dir/negatives/negative_samples.parquet
    output_dir: str = "05_model_output/checkpoints/finetune"
    init_ckpt: str = ""              # pretrain checkpoint to load from

    # Run control
    epochs: int = 120
    training_stage: Literal["all", "stage1", "stage2"] = "all"
    batch_size_pos: int = 12
    batch_size_pair: int = 12
    selection_metric: Literal["auto", "val_loss", "val_pair_acc", "val_pair_same_acc"] = "auto"
    freeze_backbone_epochs: int = 3
    unfreeze_dna_epoch: int = 1
    unfreeze_protein_epoch: int = 1
    transfer_distill_epochs: int = 3
    early_stop_patience: int = 12
    early_stop_start: int = 4
    pair_balance_types: bool = True
    pair_weight_same_site: float = 4.0
    pair_weight_adsorption: float = 0.75
    pair_type_filter: Literal["all", "same_only", "ads_only"] = "all"
    disable_folding_features: bool = False
    finetune_head_dropout_override: float = 0.0
    freeze_kd_head: bool = False
    freeze_struct_head: bool = False
    disable_tqdm: bool = False
    resume: bool = False
    seed: int = 1352

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "FinetuneRunConfig":
        cfg = cls()
        cfg.protein = ProteinTowerConfig(**d.get("protein", {}))
        cfg.dna = DNATowerConfig(**d.get("dna", {}))
        cfg.heads = HeadConfig(**d.get("heads", {}))
        cfg.training = TrainingConfig(**d.get("training", {}))
        for k, v in d.items():
            if k not in {"protein", "dna", "heads", "training"}:
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        return cfg
