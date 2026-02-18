from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


@dataclass
class ModelConfig:
    vocab_size: int = 50277
    embedding_dim: int = 384
    num_layers: int = 6
    num_heads: int = 6
    ffn_dim_multiplier: float = 1.0
    max_seq_len: int = 256
    norm_eps: float = 1e-5
    ebt_type: str = "time_embed"
    use_rope: bool = True
    normalize_initial_condition: bool = True
    normalize_initial_condition_only_first_step: bool = False
    vocab_to_embed_uses_prob_dist: bool = False


@dataclass
class MCMCConfig:
    num_steps: int = 2
    step_size: float = 500.0
    step_size_learnable: bool = True
    step_size_lr_multiplier: float = 1500.0
    randomize_step_size_scale: float = 1.0
    randomize_num_steps: int = 0
    randomize_num_steps_min: int = 0
    no_detach: bool = False
    truncate: bool = False
    langevin_noise: float = 0.0
    replay_buffer: bool = False
    replay_buffer_size: int = 192
    replay_buffer_batch_fraction: float = 0.5
    gaussian_random_noise_scaling: float = 1.0


@dataclass
class OptimConfig:
    optimizer: str = "adamw"
    learning_rate: float = 1.2e-3
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.01
    warmup_steps: int = 10_000
    max_steps: int = 1_000_000
    min_lr_scale: float = 10.0
    grad_clip_norm: float = 1.0
    amp_dtype: str = "bf16"
    accumulate_grad_batches: int = 2


@dataclass
class EMAConfig:
    enabled: bool = False
    decay: float = 0.999


@dataclass
class DataConfig:
    dataset_name: str = "pajama"
    dataset_dir: str = ""
    tokenizer_name: str = "EleutherAI/gpt-neox-20b"
    context_length: int = 256
    validation_split_pct: float = 5e-4
    pretokenize_dataset: bool = False
    num_workers: int = 12
    pin_memory: bool = True
    synthetic_fallback: bool = False
    synthetic_size: int = 10000
    use_precomputed_embeddings: bool = False
    precomputed_path: str = ""


@dataclass
class TrainConfig:
    seed: int = 33
    deterministic: bool = False
    batch_size_per_device: int = 32
    log_every_n_steps: int = 50
    eval_every_n_steps: int = 1000
    save_every_n_steps: int = 1000
    output_dir: str = "./logs"
    run_name: str = "ebt"
    dry_run: bool = False
    device: str = "cuda"


@dataclass
class InferenceConfig:
    infer_ebt_num_steps: int = 2
    infer_generated_samples: int = 1
    infer_langevin_dynamics_noise: float = 0.0
    infer_energy_sampling_technique: str = "min"
    infer_max_gen_len: int = 16
    infer_temp: float = 0.0
    infer_topp: float = 0.9


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    mcmc: MCMCConfig = field(default_factory=MCMCConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    ema: EMAConfig = field(default_factory=EMAConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)


PRESET_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "s1_official": {
        "mcmc": {
            "num_steps": 2,
            "step_size": 500.0,
            "step_size_learnable": True,
            "step_size_lr_multiplier": 1500.0,
            "randomize_step_size_scale": 1.0,
            "randomize_num_steps": 0,
            "randomize_num_steps_min": 0,
            "no_detach": False,
            "truncate": False,
            "langevin_noise": 0.0,
            "replay_buffer": False,
        },
        "optim": {
            "learning_rate": 1.2e-3,
            "weight_decay": 0.01,
            "warmup_steps": 10_000,
            "min_lr_scale": 10.0,
            "accumulate_grad_batches": 2,
        },
        "data": {
            "dataset_name": "pajama",
            "validation_split_pct": 5e-4,
            "tokenizer_name": "EleutherAI/gpt-neox-20b",
            "context_length": 256,
            "num_workers": 12,
        },
        "model": {
            "ebt_type": "time_embed",
            "normalize_initial_condition": True,
        },
    },
    "s2_official": {
        "mcmc": {
            "num_steps": 1,
            "step_size": 5.0,
            "step_size_learnable": False,
            "randomize_step_size_scale": 2.0,
            "randomize_num_steps": 2,
            "randomize_num_steps_min": 2,
            "no_detach": True,
            "truncate": True,
            "langevin_noise": 3.0,
            "replay_buffer": True,
        },
        "optim": {
            "learning_rate": 1.2e-3,
            "weight_decay": 0.01,
            "warmup_steps": 10_000,
            "min_lr_scale": 10.0,
            "accumulate_grad_batches": 2,
        },
        "data": {
            "dataset_name": "pajama",
            "validation_split_pct": 5e-4,
            "tokenizer_name": "EleutherAI/gpt-neox-20b",
            "context_length": 256,
            "num_workers": 12,
        },
        "model": {
            "ebt_type": "time_embed",
            "normalize_initial_condition": True,
        },
    },
    "paper_strict": {
        "mcmc": {
            "truncate": True,
            "no_detach": True,
            "replay_buffer": False,
            "randomize_num_steps": 0,
            "randomize_step_size_scale": 1.0,
            "langevin_noise": 0.0,
        }
    },
}


def _to_dict(cfg: ExperimentConfig) -> Dict[str, Any]:
    return asdict(cfg)


def _deep_update(target: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value
    return target


def _coerce_like(value: str, reference: Any) -> Any:
    if isinstance(reference, bool):
        lowered = value.lower()
        if lowered in {"1", "true", "yes", "y", "on"}:
            return True
        if lowered in {"0", "false", "no", "n", "off"}:
            return False
        raise ValueError(f"cannot parse bool from {value}")
    if isinstance(reference, int) and not isinstance(reference, bool):
        return int(value)
    if isinstance(reference, float):
        return float(value)
    if isinstance(reference, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _set_dotted(cfg_dict: Dict[str, Any], dotted_key: str, raw_value: str) -> None:
    keys = dotted_key.split(".")
    cursor = cfg_dict
    for key in keys[:-1]:
        if key not in cursor or not isinstance(cursor[key], dict):
            raise KeyError(f"unknown config key: {dotted_key}")
        cursor = cursor[key]
    leaf = keys[-1]
    if leaf not in cursor:
        raise KeyError(f"unknown config key: {dotted_key}")
    cursor[leaf] = _coerce_like(raw_value, cursor[leaf])


def config_from_dict(data: Dict[str, Any]) -> ExperimentConfig:
    default = _to_dict(ExperimentConfig())
    merged = _deep_update(default, copy.deepcopy(data))
    return ExperimentConfig(
        model=ModelConfig(**merged["model"]),
        mcmc=MCMCConfig(**merged["mcmc"]),
        optim=OptimConfig(**merged["optim"]),
        ema=EMAConfig(**merged["ema"]),
        data=DataConfig(**merged["data"]),
        train=TrainConfig(**merged["train"]),
        inference=InferenceConfig(**merged["inference"]),
    )


def load_config(config_path: Optional[str], overrides: Iterable[str], preset: Optional[str] = None) -> ExperimentConfig:
    data: Dict[str, Any] = {}
    if config_path:
        path = Path(config_path)
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

    if preset is not None:
        if preset not in PRESET_OVERRIDES:
            raise ValueError(f"unknown preset: {preset}")
        data = _deep_update(copy.deepcopy(data), copy.deepcopy(PRESET_OVERRIDES[preset]))

    cfg = config_from_dict(data)
    cfg_dict = _to_dict(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got: {item}")
        key, raw_value = item.split("=", 1)
        _set_dotted(cfg_dict, key, raw_value)
    return config_from_dict(cfg_dict)


def save_config(config: ExperimentConfig, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_to_dict(config), f, indent=2, sort_keys=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Faithful EBT implementation")
    parser.add_argument("mode", choices=["train", "eval", "infer", "sanity"], help="execution mode")
    parser.add_argument("--config", type=str, default=None, help="path to JSON config")
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        choices=list(PRESET_OVERRIDES.keys()),
        help="optional built-in preset: s1_official, s2_official, paper_strict",
    )
    parser.add_argument(
        "--override",
        type=str,
        nargs="*",
        default=[],
        help="dotted key=value overrides, e.g. model.embedding_dim=768",
    )
    parser.add_argument("--checkpoint", type=str, default="", help="checkpoint path for eval/infer")
    parser.add_argument("--prompt", type=str, default="", help="text prompt for infer mode")
    parser.add_argument("--num_samples", type=int, default=1, help="number of samples for infer mode")
    return parser
