from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    step: int,
    config_dict: Dict[str, Any],
    ema_state: Optional[Dict[str, torch.Tensor]] = None,
    rng_state: Optional[Dict[str, Any]] = None,
    git_commit: Optional[str] = None,
) -> None:
    out = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "step": step,
        "config": config_dict,
        "ema": ema_state,
        "rng_state": rng_state,
        "git_commit": git_commit,
    }
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path_obj)


def load_checkpoint(path: str, map_location: str = "cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location)


def checkpoint_matches_config(checkpoint: Dict[str, Any], config_dict: Dict[str, Any]) -> tuple[bool, str]:
    if "config" not in checkpoint:
        return False, "checkpoint missing config snapshot"
    matches = checkpoint["config"] == config_dict
    if matches:
        return True, "checkpoint config matches requested config"
    return False, "checkpoint config mismatch"
