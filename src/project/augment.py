from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor


def add_langevin_noise(logits: Tensor, noise_std: Tensor, enabled: bool) -> Tensor:
    """Eq. (2) Langevin noise injection for energy landscape exploration."""
    if not enabled:
        return logits
    return logits + torch.randn_like(logits) * noise_std


def randomize_step_size(base_alpha: Tensor, scale: float, shape: Optional[tuple[int, ...]] = None) -> Tensor:
    """Sample alpha uniformly from [alpha/scale, alpha*scale] when scale != 1."""
    if scale == 1.0:
        return base_alpha
    if shape is None:
        raise ValueError("shape must be provided when randomizing step size")
    low = base_alpha / scale
    high = base_alpha * scale
    return low + torch.rand(shape, device=base_alpha.device, dtype=base_alpha.dtype) * (high - low)
