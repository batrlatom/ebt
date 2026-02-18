from __future__ import annotations

from dataclasses import asdict
from typing import Dict

import torch
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .dataset import build_tokenizer, build_train_val_datasets
from .model import EBTLanguageModel
from .utils.checkpoint import load_checkpoint
from .utils.dist import all_reduce_mean, init_distributed, is_rank0
from .utils.seed import set_seed


def _to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _evaluate(model: EBTLanguageModel, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    agg_loss = torch.zeros((), device=device)
    agg_ppl = torch.zeros((), device=device)
    count = 0
    with torch.no_grad():
        for batch in loader:
            batch = _to_device(batch, device)
            out = model.forward_loss_wrapper(batch, phase="valid")
            agg_loss = agg_loss + out["loss_total"].detach()
            agg_ppl = agg_ppl + out["perplexity"].detach()
            count += 1

    count_t = torch.tensor(float(max(count, 1)), device=device)
    loss = all_reduce_mean(agg_loss / count_t)
    ppl = all_reduce_mean(agg_ppl / count_t)
    return {"loss_total": float(loss.item()), "perplexity": float(ppl.item())}


def evaluate_from_checkpoint(config: ExperimentConfig, checkpoint_path: str) -> Dict[str, float]:
    rank, _, local_rank = init_distributed(config.train.device)
    device = torch.device(config.train.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        device = torch.device(f"cuda:{local_rank}")

    set_seed(config.train.seed + rank, deterministic=config.train.deterministic)
    tokenizer = build_tokenizer(config.data.tokenizer_name)
    config.model.vocab_size = len(tokenizer)
    config.model.max_seq_len = config.data.context_length

    _, val_ds, collator = build_train_val_datasets(config, tokenizer)
    loader = DataLoader(
        val_ds,
        batch_size=config.train.batch_size_per_device,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        collate_fn=collator,
        drop_last=False,
    )

    model = EBTLanguageModel(config=config, pad_token_id=tokenizer.pad_token_id).to(device)
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model"])

    stats = _evaluate(model, loader, device)
    if is_rank0():
        print({"eval": stats, "checkpoint": checkpoint_path})
    return stats
