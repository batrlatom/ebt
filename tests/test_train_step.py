from __future__ import annotations

from dataclasses import asdict

import torch

from src.project.config import ExperimentConfig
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
    cfg.mcmc.langevin_noise = 0.0
    cfg.optim.max_steps = 10
    cfg.optim.warmup_steps = 2
    cfg.optim.grad_clip_norm = 1.0
    cfg.train.device = "cpu"
    return cfg


def test_single_train_step_and_checkpoint_roundtrip(tmp_path) -> None:
    cfg = _test_config()
    model = EBTLanguageModel(config=cfg, pad_token_id=0)
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)
    model.train()

    batch = {"input_ids": torch.randint(0, cfg.model.vocab_size, (2, cfg.data.context_length + 1))}
    ref_param = model.energy_head.weight.detach().clone()

    outputs = model.forward_loss_wrapper(batch, phase="train")
    assert torch.isfinite(outputs["loss_total"]).all()

    outputs["loss_total"].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.optim.grad_clip_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()

    assert not torch.allclose(model.energy_head.weight.detach(), ref_param)

    ckpt_path = tmp_path / "step_0000001.pt"
    save_checkpoint(
        path=str(ckpt_path),
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=1,
        config_dict=asdict(cfg),
        ema_state=None,
    )
    payload = load_checkpoint(str(ckpt_path), map_location="cpu")
    assert payload["step"] == 1
    assert payload["config"]["model"]["embedding_dim"] == cfg.model.embedding_dim

    reloaded = EBTLanguageModel(config=cfg, pad_token_id=0)
    reloaded.load_state_dict(payload["model"])
    reloaded.eval()
    with torch.no_grad():
        valid_out = reloaded.forward_loss_wrapper(batch, phase="valid")
    assert torch.isfinite(valid_out["loss_total"]).all()
