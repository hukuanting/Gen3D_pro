from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal


@dataclass
class DiffusionGeneratorConfig:
    pad_token_id: int = 0
    a_token_id: int = 1
    c_token_id: int = 2
    g_token_id: int = 3
    t_token_id: int = 4
    n_token_id: int = 5
    mask_token_id: int = 6
    vocab_size: int = 7

    hidden_dim: int = 256
    num_layers: int = 6
    num_heads: int = 8
    dim_feedforward: int = 1024
    dropout: float = 0.1
    max_seq_len: int = 120

    site_emb_dim: int = 256
    site_max_nodes: int = 128
    raw_lock_dim: int = 33
    raw_esm_dim: int = 64
    use_raw_site_conditioner: bool = True

    num_diffusion_steps: int = 48
    min_mask_prob: float = 0.03
    max_mask_prob: float = 0.90
    random_replace_prob: float = 0.10
    loss_on: Literal["all", "corrupted"] = "all"
    label_smoothing: float = 0.0
    conditioning_dropout_prob: float = 0.10

    use_length_conditioning: bool = True
    length_token_bins: int = 14
    sample_allow_n: bool = False
    default_temperature: float = 0.95
    default_guidance_scale: float = 1.4


@dataclass
class DiffusionGeneratorTrainingConfig:
    diffusion: DiffusionGeneratorConfig = field(default_factory=DiffusionGeneratorConfig)
    conditioning_mode: Literal["frozen_scorer", "raw_site"] = "frozen_scorer"

    site_encoder_ckpt: str = ""
    scorer_ckpt: str = ""
    feature_dir: str = "03_training_data/finetune"
    metadata_path: str = ""
    pretrain_feature_dir: str = "03_training_data/pretrain"
    pretrain_metadata_path: str = ""
    include_pretrain_graphs: bool = True
    exclude_blind_hotspots: bool = True
    max_pretrain_rows: int = 0
    pretrain_max_ratio: int = 4
    pretrain_source_weight: float = 0.20
    pretrain_source_weight_final: float = 0.05
    finetune_source_weight: float = 1.0
    finetune_only_last_epochs: int = 20

    output_dir: str = "05_model_output/checkpoints/generator_diffusion_official_v1"
    init_ckpt: str = ""
    resume: bool = False
    seed: int = 42

    min_seq_len: int = 15
    max_seq_len: int = 80
    max_train_rows: int = 0
    max_val_rows: int = 0
    validation_fraction: float = 0.10
    validation_split_on: str = "sequence"
    epochs: int = 80
    batch_size: int = 16
    num_workers: int = 8
    pin_memory: bool = True
    persistent_workers: bool = False
    prefetch_factor: int = 2
    grad_accum_steps: int = 2
    lr: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.08
    min_lr_ratio: float = 0.08
    max_grad_norm: float = 1.0
    use_amp: bool = True
    use_ema: bool = True
    ema_decay: float = 0.999
    disable_tqdm: bool = False

    curriculum_warmup_epochs: int = 24
    curriculum_start_t_frac: float = 0.35

    augment_condition: bool = True
    site_embedding_noise_std: float = 0.01
    site_node_dropout_prob: float = 0.03
    raw_feature_dropout_prob: float = 0.02
    raw_coord_noise_std: float = 0.0

    validation_max_sites: int = 64
    validation_num_generate: int = 64
    validation_temperature: float = 0.95
    validation_guidance_scale: float = 1.4
    selection_metric: Literal["loss", "validity", "compat", "composite"] = "composite"
    selection_weight_loss: float = 1.0
    selection_weight_validity: float = 0.05
    selection_weight_compat: float = 0.08
    early_stop_patience: int = 10
    early_stop_start: int = 8

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "DiffusionGeneratorTrainingConfig":
        cfg = cls()
        cfg.diffusion = DiffusionGeneratorConfig(**d.get("diffusion", {}))
        for key, value in d.items():
            if key != "diffusion" and hasattr(cfg, key):
                setattr(cfg, key, value)
        return cfg
