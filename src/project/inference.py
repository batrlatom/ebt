from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch import Tensor

from .config import ExperimentConfig, InferenceConfig, config_from_dict
from .dataset import build_tokenizer
from .model import EBTLanguageModel
from .utils.checkpoint import load_checkpoint


def _sample_top_p(probs: Tensor, p: float) -> Tensor:
    probs_sorted, idx_sorted = torch.sort(probs, dim=-1, descending=True)
    cumsum = torch.cumsum(probs_sorted, dim=-1)
    mask = cumsum - probs_sorted > p
    probs_sorted = probs_sorted.masked_fill(mask, 0.0)
    den = probs_sorted.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    probs_sorted = probs_sorted / den
    sampled = torch.multinomial(probs_sorted, num_samples=1)
    return torch.gather(idx_sorted, -1, sampled)


def _decode_step(logits: Tensor, temperature: float, top_p: float) -> Tensor:
    if temperature > 0:
        probs = torch.softmax(logits / max(temperature, 1e-6), dim=-1)
        return _sample_top_p(probs, top_p).squeeze(-1)
    return logits.argmax(dim=-1)


def load_model_from_checkpoint(checkpoint_path: str, device: torch.device) -> Tuple[EBTLanguageModel, ExperimentConfig]:
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    config = config_from_dict(checkpoint["config"])
    tokenizer = build_tokenizer(config.data.tokenizer_name)
    config.model.vocab_size = len(tokenizer)
    config.model.max_seq_len = config.data.context_length

    model = EBTLanguageModel(config=config, pad_token_id=tokenizer.pad_token_id)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, config


def run_batched_inference(
    checkpoint_path: str,
    prompts: List[str],
    device: str = "cuda",
    max_gen_len: int = 16,
    num_samples: int = 1,
) -> List[Dict[str, str]]:
    torch_device = torch.device(device if torch.cuda.is_available() else "cpu")
    model, config = load_model_from_checkpoint(checkpoint_path, torch_device)
    tokenizer = build_tokenizer(config.data.tokenizer_name)

    infer_cfg = InferenceConfig(
        infer_ebt_num_steps=config.inference.infer_ebt_num_steps,
        infer_generated_samples=max(num_samples, config.inference.infer_generated_samples),
        infer_langevin_dynamics_noise=config.inference.infer_langevin_dynamics_noise,
        infer_energy_sampling_technique=config.inference.infer_energy_sampling_technique,
        infer_max_gen_len=max_gen_len,
        infer_temp=config.inference.infer_temp,
        infer_topp=config.inference.infer_topp,
    )

    batch = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=config.data.context_length,
    )
    tokens = batch["input_ids"].to(torch_device)

    with torch.no_grad():
        for _ in range(max_gen_len):
            context = tokens[:, -config.data.context_length :]
            logits, _ = model.predict_next_logits(context_ids=context, infer_cfg=infer_cfg)
            next_logits = logits[:, -1, :]
            next_token = _decode_step(next_logits, temperature=infer_cfg.infer_temp, top_p=infer_cfg.infer_topp)
            tokens = torch.cat([tokens, next_token.unsqueeze(-1)], dim=1)

    outputs: List[Dict[str, str]] = []
    for prompt, seq in zip(prompts, tokens):
        text = tokenizer.decode(seq.tolist(), skip_special_tokens=True)
        outputs.append({"prompt": prompt, "generation": text})
    return outputs
