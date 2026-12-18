from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal


@dataclass
class GeneratorConfig:
    # Vocabulary
    pad_token_id: int = 0
    a_token_id: int = 1
    c_token_id: int = 2
    g_token_id: int = 3
    t_token_id: int = 4
    n_token_id: int = 5
    bos_token_id: int = 6
    eos_token_id: int = 7
    vocab_size: int = 8

    # Architecture
    embed_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 6
    num_heads: int = 8
    dim_feedforward: int = 1024         # W6: 4×hidden_dim (was 512)
    dropout: float = 0.1
    max_seq_len: int = 120

    # Regularization — Stochastic Depth (linearly scaled per layer)
    drop_path_rate: float = 0.0

    # Positional encoding: "rope" (W3, recommended) or "sinusoidal" (legacy)
    pos_encoding: Literal["rope", "sinusoidal"] = "rope"

    # Conditioning — W1: multi-token site representation
    site_emb_dim: int = 256
    cross_attn_every_n: int = 2
    use_multi_token_site: bool = True   # True = per-node [B,N,D]; False = single [B,1,D] (legacy)
    site_max_nodes: int = 128           # max site graph nodes kept for cross-attention padding

    # Conditioning — W5: length token
    use_length_conditioning: bool = True
    length_token_bins: int = 14         # 14 bins × 5nt = 70nt coverage [15,80]

    # Generation defaults
    default_temperature: float = 0.8
    default_top_k: int = 4
    default_top_p: float = 0.95
    default_repetition_penalty: float = 1.1   # W8: >1.0 penalises already-generated tokens


@dataclass
class GeneratorPretrainConfig:
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    sequence_view: Literal["full"] = "full"
    primer_trim_left: int = 0
    primer_trim_right: int = 0
    pretrain_metadata_path: str = "03_training_data/pretrain/metadata.parquet"
    finetune_metadata_path: str = "03_training_data/finetune/metadata.parquet"
    raw_sequence_csv_paths: list[str] = field(
        default_factory=lambda: [
            "01_raw_data/finetune/raw/aptadb_aptamer.csv",
            "01_raw_data/finetune/raw/aptadb_interaction.csv",
            "01_raw_data/finetune/raw/aptagen_with_uniprot_and_pdb.csv",
            "01_raw_data/finetune/raw/aptamerbase_aptamers.csv",
            "01_raw_data/finetune/raw/utexas_aptamers.csv",
        ]
    )
    output_dir: str = "05_model_output/checkpoints/generator_lm_pretrain"
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.1
    max_grad_norm: float = 1.0
    epochs: int = 30
    batch_size: int = 64
    num_workers: int = 8
    grad_accum_steps: int = 1
    label_smoothing: float = 0.02
    augment_reverse_complement_prob: float = 0.3
    augment_substitution_prob: float = 0.05
    random_crop_prob: float = 0.2
    max_train_sequences: int = 0
    min_seq_len: int = 15
    max_seq_len: int = 80
    validation_num_generate: int = 64
    early_stop_patience: int = 8
    early_stop_start: int = 5
    seed: int = 42
    use_amp: bool = True
    disable_tqdm: bool = False
    resume: bool = False
    init_ckpt: str = ""
    # EMA — exponential moving average of generator weights
    use_ema: bool = True
    ema_decay: float = 0.999

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "GeneratorPretrainConfig":
        cfg = cls()
        cfg.generator = GeneratorConfig(**d.get("generator", {}))
        for k, v in d.items():
            if k != "generator" and hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


@dataclass
class GeneratorFinetuneConfig:
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    sequence_view: Literal["full"] = "full"
    primer_trim_left: int = 0
    primer_trim_right: int = 0
    generation_mode: Literal["retrieval_augmented", "de_novo"] = "retrieval_augmented"
    site_encoder_ckpt: str = ""
    pretrain_feature_dir: str = "03_training_data/pretrain"
    pretrain_metadata_path: str = ""
    feature_dir: str = "03_training_data/finetune"
    metadata_path: str = ""
    include_pretrain_graphs: bool = True
    exclude_blind_hotspots: bool = True
    max_pretrain_rows: int = 0
    pretrain_max_ratio: int = 4
    pretrain_source_weight: float = 0.35
    pretrain_source_weight_final: float = 0.35
    finetune_source_weight: float = 1.0
    finetune_only_last_epochs: int = 0
    output_dir: str = "05_model_output/checkpoints/generator_conditional_finetune"
    scorer_ckpt: str = ""
    lr: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.1
    max_grad_norm: float = 1.0
    epochs: int = 80
    batch_size: int = 24
    num_workers: int = 8
    grad_accum_steps: int = 1
    label_smoothing: float = 0.05         # W6: bumped from 0.02 (vocab=8 needs stronger smoothing)
    lambda_struct_reg: float = 0.05
    lambda_rdrop: float = 0.1
    lambda_specificity_reg: float = 0.0
    specificity_reg_max_offtargets: int = 4
    kd_weight_power: float = 0.0
    augment: bool = True
    augment_reverse_complement_prob: float = 0.15
    augment_substitution_prob: float = 0.02
    augment_random_crop_prob: float = 0.0
    validation_num_generate: int = 32
    validation_max_sites: int = 32
    selection_metric: Literal["loss", "compat", "validity", "specificity", "composite"] = "loss"
    selection_weight_loss: float = 1.0
    selection_weight_compat: float = 0.0
    selection_weight_validity: float = 0.0
    selection_weight_specificity: float = 0.0
    early_stop_patience: int = 10
    early_stop_start: int = 6
    use_amp: bool = True
    disable_tqdm: bool = False
    resume: bool = False
    init_ckpt: str = ""
    seed: int = 42
    # EMA
    use_ema: bool = True
    ema_decay: float = 0.999

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "GeneratorFinetuneConfig":
        cfg = cls()
        cfg.generator = GeneratorConfig(**d.get("generator", {}))
        for k, v in d.items():
            if k != "generator" and hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


@dataclass
class DPOConfig:
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    sequence_view: Literal["full"] = "full"
    primer_trim_left: int = 0
    primer_trim_right: int = 0
    reward_mode: Literal[
        "scorer_validity",
        "scorer_only",
        "scorer_specificity",
        "scorer_specificity_validity",
    ] = "scorer_specificity_validity"
    generator_ckpt: str = ""
    scorer_ckpt: str = ""
    feature_dir: str = "03_training_data/finetune"
    output_dir: str = "05_model_output/checkpoints/generator_dpo"
    beta: float = 0.1
    specificity_max_offtargets: int = 8
    specificity_margin_weight: float = 1.0
    specificity_kd_weight: float = 0.0
    rebuild_preferences_every_n_epochs: int = 5  # W4: 0 = static (legacy), >0 = iterative DPO
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.1
    max_grad_norm: float = 1.0
    epochs: int = 20
    batch_size: int = 16
    num_workers: int = 8
    grad_accum_steps: int = 1
    num_candidates: int = 64
    top_fraction: float = 0.25
    bottom_fraction: float = 0.25
    max_sites_per_build: int = 0
    min_candidate_length: int = 15
    max_candidate_length: int = 120
    validation_num_generate: int = 32
    early_stop_patience: int = 6
    early_stop_start: int = 4
    reference_mode: Literal["frozen_init", "external_ckpt"] = "frozen_init"
    reference_ckpt: str = ""
    use_amp: bool = True
    disable_tqdm: bool = False
    resume: bool = False
    init_ckpt: str = ""
    seed: int = 42
    # EMA — disabled by default for DPO (frozen reference is already separate)
    use_ema: bool = False
    ema_decay: float = 0.999
    # Reward smoothing: weight each pair by its normalised score gap (soft DPO)
    use_soft_labels: bool = False
    # Data filtering: drop pairs whose reward gap is below this percentile (0 = disabled)
    min_reward_gap_percentile: float = 0.0
    # KL regularisation: λ × mean-squared log-ratio to keep policy near reference
    lambda_kl_reg: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "DPOConfig":
        cfg = cls()
        cfg.generator = GeneratorConfig(**d.get("generator", {}))
        for k, v in d.items():
            if k != "generator" and hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg
