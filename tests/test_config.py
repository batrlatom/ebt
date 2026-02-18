from __future__ import annotations

from dataclasses import asdict

import torch

from src.project.config import ExperimentConfig, config_from_dict, load_config
from src.project.model import EBTLanguageModel
from src.project.optim import build_optimizer_and_scheduler
from src.project.utils.checkpoint import load_checkpoint, save_checkpoint


def _test_config() -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.model.vocab_size = 64
    cfg.model.embedding_dim = 32
    cfg.model.num_layers = 2
    cfg.model.num_heads = 4
    cfg.model.max_seq_len = 8
    cfg.data.context_length = 8
    cfg.mcmc.num_steps = 2
    cfg.optim.max_steps = 10
    cfg.optim.warmup_steps = 2
    cfg.train.device = "cpu"
    return cfg


def test_default_config_matches_locked_spec_defaults() -> None:
    cfg = ExperimentConfig()
    assert cfg.data.context_length == 256
    assert cfg.optim.optimizer == "adamw"
    assert cfg.optim.learning_rate == 1.2e-3
    assert cfg.optim.warmup_steps == 10_000
    assert cfg.optim.min_lr_scale == 10.0
    assert cfg.optim.weight_decay == 0.01
    assert cfg.optim.grad_clip_norm == 1.0
    assert cfg.mcmc.num_steps == 2
    assert cfg.mcmc.step_size == 500.0
    assert cfg.mcmc.step_size_learnable is True
    assert cfg.mcmc.step_size_lr_multiplier == 1500.0
    assert cfg.mcmc.langevin_noise == 0.0
    assert cfg.model.ebt_type == "time_embed"
    assert cfg.data.tokenizer_name == "EleutherAI/gpt-neox-20b"


def test_s1_preset_alignment() -> None:
    cfg = load_config(config_path=None, overrides=[], preset="s1_official")
    assert cfg.mcmc.num_steps == 2
    assert cfg.mcmc.step_size == 500.0
    assert cfg.mcmc.step_size_learnable is True
    assert cfg.mcmc.no_detach is False
    assert cfg.mcmc.truncate is False
    assert cfg.mcmc.replay_buffer is False
    assert cfg.model.ebt_type == "time_embed"


def test_override_parsing_and_types() -> None:
    cfg = load_config(
        config_path=None,
        overrides=[
            "model.embedding_dim=48",
            "mcmc.truncate=true",
            "optim.learning_rate=0.0009",
            "data.context_length=42",
        ],
        preset=None,
    )
    assert cfg.model.embedding_dim == 48
    assert cfg.mcmc.truncate is True
    assert cfg.optim.learning_rate == 0.0009
    assert cfg.data.context_length == 42


def test_checkpoint_roundtrip_restores_config() -> None:
    cfg = _test_config()
    model = EBTLanguageModel(config=cfg, pad_token_id=0)
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)

    # Materialize optimizer/scheduler state once.
    batch = {"input_ids": torch.randint(0, cfg.model.vocab_size, (2, cfg.data.context_length + 1))}
    outputs = model.forward_loss_wrapper(
        batch,
        phase="train",
    )
    outputs["loss_total"].backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        ckpt_path = f"{td}/ckpt.pt"
        save_checkpoint(
            path=ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=3,
            config_dict=asdict(cfg),
            ema_state=None,
        )
        payload = load_checkpoint(ckpt_path, map_location="cpu")
        cfg_loaded = config_from_dict(payload["config"])

    assert payload["step"] == 3
    assert cfg_loaded.model.embedding_dim == cfg.model.embedding_dim
    assert cfg_loaded.mcmc.step_size == cfg.mcmc.step_size
    assert cfg_loaded.data.context_length == cfg.data.context_length
