from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import torch
from torch import nn

from .config import ExperimentConfig


class WarmupCosineScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int, min_lr_scale: float) -> None:
        self.warmup_steps = max(warmup_steps, 0)
        self.total_steps = max(total_steps, 1)
        self.min_lr_scale = min_lr_scale
        super().__init__(optimizer)

    def get_lr(self) -> List[float]:
        step = self.last_epoch + 1
        out: List[float] = []
        for base_lr in self.base_lrs:
            min_lr = base_lr / self.min_lr_scale
            if self.warmup_steps > 0 and step <= self.warmup_steps:
                lr = base_lr * (step / self.warmup_steps)
            else:
                progress = min(max((step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1), 0.0), 1.0)
                cosine = 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.141592653589793))).item()
                lr = min_lr + (base_lr - min_lr) * cosine
            out.append(lr)
        return out


def build_optimizer_and_scheduler(model: nn.Module, config: ExperimentConfig) -> Tuple[torch.optim.Optimizer, WarmupCosineScheduler]:
    alpha_params: List[nn.Parameter] = []
    other_params: List[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith("alpha"):
            alpha_params.append(param)
        else:
            other_params.append(param)

    if config.optim.optimizer.lower() != "adamw":
        raise ValueError("only AdamW is implemented in this repository")

    param_groups = []
    if alpha_params:
        param_groups.append(
            {
                "params": alpha_params,
                "lr": config.optim.learning_rate * config.mcmc.step_size_lr_multiplier,
                "weight_decay": 0.0,
            }
        )
    param_groups.append(
        {
            "params": other_params,
            "lr": config.optim.learning_rate,
            "weight_decay": config.optim.weight_decay,
        }
    )

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=config.optim.learning_rate,
        betas=(config.optim.beta1, config.optim.beta2),
        eps=config.optim.eps,
    )
    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        warmup_steps=config.optim.warmup_steps,
        total_steps=config.optim.max_steps,
        min_lr_scale=config.optim.min_lr_scale,
    )
    return optimizer, scheduler
