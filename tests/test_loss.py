from __future__ import annotations

import torch
import torch.nn.functional as F

from src.project.config import ExperimentConfig
from src.project.loss import aggregate_reconstruction_loss, cross_entropy_per_step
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


def test_cross_entropy_per_step_matches_manual_nll() -> None:
    bsz, seq, vocab = 2, 5, 11
    logits_steps = [torch.randn(bsz, seq, vocab), torch.randn(bsz, seq, vocab)]
    targets = torch.randint(0, vocab, (bsz, seq))

    losses = cross_entropy_per_step(logits_steps=logits_steps, targets=targets, pad_token_id=-100)
    assert len(losses) == 2

    target_flat = targets.reshape(-1)
    manual_losses = [
        F.nll_loss(torch.log_softmax(step, dim=-1).reshape(-1, vocab), target_flat, ignore_index=-100)
        for step in logits_steps
    ]
    assert torch.allclose(losses[0], manual_losses[0], atol=1e-6, rtol=1e-6)
    assert torch.allclose(losses[1], manual_losses[1], atol=1e-6, rtol=1e-6)


def test_aggregate_reconstruction_loss_reduction_modes() -> None:
    step_losses = [torch.tensor(2.0), torch.tensor(4.0)]

    mean_recon, mean_final, _ = aggregate_reconstruction_loss(step_losses=step_losses, truncate=False)
    assert torch.allclose(mean_recon, torch.tensor(3.0))
    assert torch.allclose(mean_final, torch.tensor(4.0))

    trunc_recon, trunc_final, _ = aggregate_reconstruction_loss(step_losses=step_losses, truncate=True)
    assert torch.allclose(trunc_recon, torch.tensor(4.0))
    assert torch.allclose(trunc_final, torch.tensor(4.0))


def test_forward_loss_wrapper_returns_required_terms_and_total_is_consistent() -> None:
    cfg = _test_config()
    model = EBTLanguageModel(config=cfg, pad_token_id=0)
    model.eval()

    bsz = 2
    batch = {"input_ids": torch.randint(0, cfg.model.vocab_size, (bsz, cfg.data.context_length + 1))}
    outputs = model.forward_loss_wrapper(batch, phase="valid")

    required = {
        "loss_total",
        "loss_term",
        "loss_term_reconstruction",
        "loss_initial_step",
        "perplexity",
        "initial_pred_energy",
        "final_pred_energy",
        "initial_final_energy_gap",
        "shape_trace_context_len",
    }
    assert required.issubset(outputs.keys())
    assert torch.allclose(outputs["loss_total"], outputs["loss_term"])


def test_truncate_setting_matches_final_step_objective() -> None:
    cfg = _test_config()
    cfg.mcmc.truncate = True
    model = EBTLanguageModel(config=cfg, pad_token_id=0)
    model.eval()

    bsz, seq = 2, cfg.data.context_length
    input_ids = torch.randint(0, cfg.model.vocab_size, (bsz, seq + 1))
    context_ids = input_ids[:, :-1]
    targets = input_ids[:, 1:]

    torch.manual_seed(1234)
    outputs = model.forward_loss_wrapper({"input_ids": input_ids}, phase="valid")

    torch.manual_seed(1234)
    logits_steps, _, _ = model.run_mcmc(
        context_ids=context_ids,
        context_embeddings=None,
        learning=False,
        no_randomness=True,
    )
    step_losses = cross_entropy_per_step(logits_steps=logits_steps, targets=targets, pad_token_id=0)
    assert torch.allclose(outputs["loss_total"], step_losses[-1], atol=1e-5, rtol=1e-5)
