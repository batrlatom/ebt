from __future__ import annotations

import pytest
import torch

from src.project.blocks import EBTCausalAttention
from src.project.config import ExperimentConfig, InferenceConfig
from src.project.model import EBTLanguageModel


def _test_config() -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.model.vocab_size = 64
    cfg.model.embedding_dim = 32
    cfg.model.num_layers = 2
    cfg.model.num_heads = 4
    cfg.model.max_seq_len = 8
    cfg.model.ffn_dim_multiplier = 1.0
    cfg.model.ebt_type = "time_embed"
    cfg.model.normalize_initial_condition = True
    cfg.model.vocab_to_embed_uses_prob_dist = False

    cfg.data.context_length = 8
    cfg.mcmc.num_steps = 2
    cfg.mcmc.randomize_num_steps = 0
    cfg.mcmc.langevin_noise = 0.0
    cfg.train.device = "cpu"
    return cfg


def test_projection_and_head_dimensions_match_spec() -> None:
    cfg = _test_config()
    model = EBTLanguageModel(config=cfg, pad_token_id=0)

    assert model.vocab_to_embed.weight.shape == (cfg.model.embedding_dim, cfg.model.vocab_size)
    assert model.energy_head.weight.shape == (1, cfg.model.embedding_dim)
    assert model.step_embedding.weight.shape[1] == cfg.model.embedding_dim
    assert model.step_embedding.weight.shape[0] >= max(8, cfg.mcmc.num_steps + cfg.mcmc.randomize_num_steps + 2)


def test_forward_energy_shapes_for_raw_and_precomputed_routes() -> None:
    cfg = _test_config()
    model = EBTLanguageModel(config=cfg, pad_token_id=0)

    bsz, seq = 2, cfg.data.context_length
    context_ids = torch.randint(0, cfg.model.vocab_size, (bsz, seq))
    predicted_logits = torch.randn(bsz, seq, cfg.model.vocab_size)

    energies_raw = model.forward_energy(predicted_logits=predicted_logits, mcmc_step=0, context_ids=context_ids)
    assert energies_raw.shape == (bsz, seq)

    observed_embeddings = torch.randn(bsz, seq, cfg.model.embedding_dim)
    energies_pre = model.forward_energy(
        predicted_logits=predicted_logits,
        mcmc_step=1,
        context_embeddings=observed_embeddings,
    )
    assert energies_pre.shape == (bsz, seq)


def test_run_mcmc_shape_trace_matches_spec() -> None:
    cfg = _test_config()
    model = EBTLanguageModel(config=cfg, pad_token_id=0)

    bsz, seq = 2, cfg.data.context_length
    context_ids = torch.randint(0, cfg.model.vocab_size, (bsz, seq))

    logits_steps, energy_steps, trace = model.run_mcmc(
        context_ids=context_ids,
        context_embeddings=None,
        learning=False,
        no_randomness=True,
    )

    assert len(logits_steps) == cfg.mcmc.num_steps
    assert len(energy_steps) == cfg.mcmc.num_steps
    for logits in logits_steps:
        assert logits.shape == (bsz, seq, cfg.model.vocab_size)
    for energies in energy_steps:
        assert energies.shape == (bsz, seq)

    assert int(trace["context_len"].item()) == seq
    assert int(trace["batch_size"].item()) == bsz


def test_predict_next_logits_shape_with_multi_sample_selection() -> None:
    cfg = _test_config()
    model = EBTLanguageModel(config=cfg, pad_token_id=0)

    infer_cfg = InferenceConfig(
        infer_ebt_num_steps=2,
        infer_generated_samples=3,
        infer_langevin_dynamics_noise=0.0,
        infer_energy_sampling_technique="min",
        infer_max_gen_len=4,
        infer_temp=0.0,
        infer_topp=0.9,
    )

    context_ids = torch.randint(0, cfg.model.vocab_size, (2, cfg.data.context_length))
    best_logits, best_energy = model.predict_next_logits(context_ids=context_ids, infer_cfg=infer_cfg)

    assert best_logits.shape == (2, cfg.data.context_length, cfg.model.vocab_size)
    assert best_energy.shape == (2, cfg.data.context_length)


def test_attention_rejects_predicted_longer_than_observed() -> None:
    attn = EBTCausalAttention(dim=32, num_heads=4, max_seq_len=16, use_rope=True)
    observed = torch.randn(2, 4, 32)
    predicted = torch.randn(2, 5, 32)
    with pytest.raises(ValueError):
        attn(observed=observed, predicted=predicted)
