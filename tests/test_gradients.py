from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from src.project.config import ExperimentConfig
from src.project.model import EBTLanguageModel
from src.project.optim import build_optimizer_and_scheduler


def _update_ema(model: torch.nn.Module, ema_model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.mul_(decay).add_(p, alpha=1.0 - decay)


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
    cfg.optim.warmup_steps = 2
    cfg.optim.max_steps = 10
    cfg.train.device = "cpu"
    return cfg


def test_expected_parameters_receive_gradients() -> None:
    cfg = _test_config()
    model = EBTLanguageModel(config=cfg, pad_token_id=0)
    model.train()

    batch = {"input_ids": torch.randint(0, cfg.model.vocab_size, (2, cfg.data.context_length + 1))}
    outputs = model.forward_loss_wrapper(batch, phase="train")
    outputs["loss_total"].backward()

    named_params = dict(model.named_parameters())
    required = [
        "embeddings.weight",
        "vocab_to_embed.weight",
        "energy_head.weight",
        "backbone.blocks.0.attn.wq.weight",
        "alpha",
    ]
    for name in required:
        assert name in named_params
        grad = named_params[name].grad
        assert grad is not None
        assert torch.isfinite(grad).all()


def test_alpha_grad_respects_step_size_learnable_flag() -> None:
    cfg_on = _test_config()
    cfg_on.mcmc.step_size_learnable = True
    model_on = EBTLanguageModel(config=cfg_on, pad_token_id=0)
    out_on = model_on.forward_loss_wrapper(
        {"input_ids": torch.randint(0, cfg_on.model.vocab_size, (2, cfg_on.data.context_length + 1))},
        phase="train",
    )
    out_on["loss_total"].backward()
    assert model_on.alpha.grad is not None

    cfg_off = _test_config()
    cfg_off.mcmc.step_size_learnable = False
    model_off = EBTLanguageModel(config=cfg_off, pad_token_id=0)
    out_off = model_off.forward_loss_wrapper(
        {"input_ids": torch.randint(0, cfg_off.model.vocab_size, (2, cfg_off.data.context_length + 1))},
        phase="train",
    )
    out_off["loss_total"].backward()
    assert model_off.alpha.grad is None


def _grad_to_first_mcmc_step(no_detach: bool) -> torch.Tensor | None:
    cfg = _test_config()
    cfg.mcmc.no_detach = no_detach
    cfg.mcmc.step_size = 0.05
    cfg.mcmc.step_size_learnable = False
    cfg.model.normalize_initial_condition = False
    model = EBTLanguageModel(config=cfg, pad_token_id=0)
    model.train()

    bsz, seq = 2, cfg.data.context_length
    context_ids = torch.randint(0, cfg.model.vocab_size, (bsz, seq))
    targets = torch.randint(0, cfg.model.vocab_size, (bsz, seq))
    logits_steps, _, _ = model.run_mcmc(
        context_ids=context_ids,
        context_embeddings=None,
        learning=True,
        no_randomness=True,
    )

    logits_steps[0].retain_grad()
    last = logits_steps[-1]
    loss = F.nll_loss(
        torch.log_softmax(last, dim=-1).reshape(-1, cfg.model.vocab_size),
        targets.reshape(-1),
    )
    loss.backward()
    return logits_steps[0].grad


def test_mcmc_detach_controls_cross_step_gradient_flow() -> None:
    grad_detached = _grad_to_first_mcmc_step(no_detach=False)
    assert grad_detached is None or torch.allclose(grad_detached, torch.zeros_like(grad_detached))

    grad_linked = _grad_to_first_mcmc_step(no_detach=True)
    assert grad_linked is not None
    assert float(grad_linked.abs().sum()) > 0.0


def test_ema_is_not_updated_by_optimizer_step_only() -> None:
    cfg = _test_config()
    model = EBTLanguageModel(config=cfg, pad_token_id=0)
    ema_model = copy.deepcopy(model)
    ema_before_step = [p.detach().clone() for p in ema_model.parameters()]
    optimizer, _ = build_optimizer_and_scheduler(model, cfg)

    batch = {"input_ids": torch.randint(0, cfg.model.vocab_size, (2, cfg.data.context_length + 1))}
    loss = model.forward_loss_wrapper(batch, phase="train")["loss_total"]
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    # Optimizer updates only model params; EMA params must remain unchanged until explicit EMA update.
    for p_ema, p_ema_ref in zip(ema_model.parameters(), ema_before_step):
        assert torch.allclose(p_ema, p_ema_ref)

    before = [p.detach().clone() for p in ema_model.parameters()]
    _update_ema(model=model, ema_model=ema_model, decay=0.9)
    changed = any(not torch.allclose(p, b) for p, b in zip(ema_model.parameters(), before))
    assert changed
