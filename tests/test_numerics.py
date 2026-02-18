from __future__ import annotations

import pytest
import torch

from src.project.augment import add_langevin_noise, randomize_step_size
from src.project.config import ExperimentConfig
from src.project.loss import aggregate_reconstruction_loss
from src.project.model import EBTLanguageModel


def _test_config() -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.model.vocab_size = 64
    cfg.model.embedding_dim = 32
    cfg.model.num_layers = 2
    cfg.model.num_heads = 4
    cfg.model.max_seq_len = 8
    cfg.data.context_length = 8
    cfg.mcmc.num_steps = 2
    cfg.mcmc.randomize_num_steps = 0
    cfg.mcmc.langevin_noise = 0.0
    cfg.train.device = "cpu"
    return cfg


def test_forward_and_loss_outputs_are_finite() -> None:
    cfg = _test_config()
    model = EBTLanguageModel(config=cfg, pad_token_id=0)
    batch = {"input_ids": torch.randint(0, cfg.model.vocab_size, (2, cfg.data.context_length + 1))}
    outputs = model.forward_loss_wrapper(batch, phase="valid")
    for value in outputs.values():
        if isinstance(value, torch.Tensor):
            assert torch.isfinite(value).all()


def test_perplexity_logging_is_stable_for_large_losses() -> None:
    _, _, ppl = aggregate_reconstruction_loss(step_losses=[torch.tensor(1000.0)], truncate=True)
    assert torch.isfinite(ppl).item()
    assert float(ppl.item()) > 0.0


def test_langevin_noise_toggle_and_shape() -> None:
    logits = torch.randn(2, 3, 7)
    noise_std = torch.tensor(0.5)

    no_noise = add_langevin_noise(logits=logits, noise_std=noise_std, enabled=False)
    with_noise = add_langevin_noise(logits=logits, noise_std=noise_std, enabled=True)

    assert torch.equal(no_noise, logits)
    assert with_noise.shape == logits.shape


def test_randomized_step_size_respects_bounds() -> None:
    base = torch.tensor(5.0)
    randomized = randomize_step_size(base_alpha=base, scale=2.0, shape=(4, 3, 1))
    assert randomized.shape == (4, 3, 1)
    assert torch.all(randomized >= 2.5)
    assert torch.all(randomized <= 10.0)


def test_cpu_autocast_forward_is_numerically_safe() -> None:
    cfg = _test_config()
    model = EBTLanguageModel(config=cfg, pad_token_id=0)
    batch = {"input_ids": torch.randint(0, cfg.model.vocab_size, (2, cfg.data.context_length + 1))}
    try:
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            outputs = model.forward_loss_wrapper(batch, phase="valid")
    except RuntimeError as exc:
        pytest.skip(f"cpu autocast not supported in this runtime: {exc}")

    for value in outputs.values():
        if isinstance(value, torch.Tensor):
            assert torch.isfinite(value).all()
