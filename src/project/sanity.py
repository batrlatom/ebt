from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch

from .config import ExperimentConfig
from .model import EBTLanguageModel
from .utils.logging import TBLogger
from .utils.seed import set_seed
from .utils.verify import run_verification_suite


def run_sanity(config: ExperimentConfig) -> Dict[str, float]:
    device = torch.device(config.train.device if torch.cuda.is_available() else "cpu")
    set_seed(config.train.seed, deterministic=True)

    pad_token_id = 0
    model = EBTLanguageModel(config=config, pad_token_id=pad_token_id).to(device)
    model.train()

    batch_size = min(config.train.batch_size_per_device, 4)
    seq_len = config.data.context_length + 1
    batch = {
        "input_ids": torch.randint(0, config.model.vocab_size, (batch_size, seq_len), device=device),
    }

    outputs = model.forward_loss_wrapper(batch, phase="train")
    loss = outputs["loss_total"]
    if not torch.isfinite(loss):
        raise ValueError("sanity check failed: non-finite loss")
    loss.backward()

    report = run_verification_suite(model, config, pad_token_id=pad_token_id, batch=batch)

    log_dir = Path(config.train.output_dir) / "tensorboard" / f"{config.train.run_name}_sanity"
    tb = TBLogger.create(str(log_dir))
    tb.scalar("sanity/loss_total", float(outputs["loss_total"].detach().item()), 0)
    tb.scalar("sanity/loss_term", float(outputs["loss_term"].detach().item()), 0)
    tb.scalar("sanity/perplexity", float(outputs["perplexity"].detach().item()), 0)
    tb.flush()
    tb.close()

    print(f"shape_trace_context_len={outputs['shape_trace_context_len'].item()}")
    for name, msg in report.details.items():
        print(f"verify_{name}: {msg}")
    print(f"verify_all_passed={report.all_passed()}")

    return {
        "loss_total": float(outputs["loss_total"].detach().item()),
        "perplexity": float(outputs["perplexity"].detach().item()),
        "verify_all_passed": 1.0 if report.all_passed() else 0.0,
    }
