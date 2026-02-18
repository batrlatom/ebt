from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import torch
from torch import Tensor
import torch.nn.functional as F


def cross_entropy_per_step(logits_steps: List[Tensor], targets: Tensor, pad_token_id: int) -> List[Tensor]:
    """Compute per-step negative log-likelihood.

    Equation anchor: Section 3.2 states the final objective uses standard categorical
    cross-entropy for language modeling after MCMC optimization.
    """

    target_flat = targets.reshape(-1)
    losses: List[Tensor] = []
    for logits in logits_steps:
        losses.append(
            F.nll_loss(
                torch.log_softmax(logits, dim=-1).reshape(-1, logits.shape[-1]),
                target_flat,
                ignore_index=pad_token_id,
            )
        )
    return losses


def aggregate_reconstruction_loss(step_losses: List[Tensor], truncate: bool) -> Tuple[Tensor, Tensor, Tensor]:
    if not step_losses:
        raise ValueError("step_losses cannot be empty")

    if truncate:
        reconstruction = step_losses[-1]
    else:
        reconstruction = torch.stack(step_losses).mean()

    final_step_loss = step_losses[-1].detach()
    # Clamp only for logging stability; reconstruction/loss_total remain unmodified.
    perplexity = torch.exp(step_losses[-1].detach().clamp(max=20.0))
    return reconstruction, final_step_loss, perplexity


def format_loss_dict(loss_total: Tensor, reconstruction: Tensor) -> Dict[str, Tensor]:
    """Return the required loss format.

    Required format:
    {
      "loss_total": Tensor,
      "loss_term": Tensor
    }
    """

    return {
        "loss_total": loss_total,
        "loss_term": reconstruction,
    }
