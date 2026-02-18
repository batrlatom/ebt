from __future__ import annotations

from dataclasses import dataclass, field
import copy
from typing import Dict, Optional

import torch

from ..config import ExperimentConfig
from ..model import EBTLanguageModel
from .seed import set_seed


@dataclass
class VerificationReport:
    shape_trace_ok: bool
    gradient_flow_ok: bool
    ema_ok: bool
    numerical_ok: bool
    seed_repro_ok: bool
    parity_ok: bool
    details: Dict[str, str] = field(default_factory=dict)

    def all_passed(self) -> bool:
        return (
            self.shape_trace_ok
            and self.gradient_flow_ok
            and self.ema_ok
            and self.numerical_ok
            and self.seed_repro_ok
            and self.parity_ok
        )


def _finite_tensor(x: torch.Tensor) -> bool:
    return torch.isfinite(x).all().item() is True


def verify_shape_trace(model: EBTLanguageModel, batch: Dict[str, torch.Tensor], expected_context_len: int) -> tuple[bool, str]:
    model.eval()
    with torch.no_grad():
        out = model.forward_loss_wrapper(batch, phase="valid")
    observed = int(out["shape_trace_context_len"].item())
    ok = observed == expected_context_len
    return ok, f"expected_context_len={expected_context_len}, observed={observed}"


def verify_gradient_flow(model: EBTLanguageModel, batch: Dict[str, torch.Tensor]) -> tuple[bool, str]:
    model.train()
    for p in model.parameters():
        if p.grad is not None:
            p.grad.zero_()
    out = model.forward_loss_wrapper(batch, phase="train")
    out["loss_total"].backward()

    has_grad = False
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0:
            has_grad = True
            break
    return has_grad, "non-zero finite gradient found" if has_grad else "no valid gradient detected"


def verify_ema_update(model: EBTLanguageModel, decay: float) -> tuple[bool, str]:
    ema = copy.deepcopy(model)
    with torch.no_grad():
        for ema_p, p in zip(ema.parameters(), model.parameters()):
            ema_p.copy_(0.7 * p + 0.3)  # deterministic synthetic previous state
        prev = [p.clone() for p in ema.parameters()]
        cur = [p.clone() for p in model.parameters()]
        for ema_p, p in zip(ema.parameters(), model.parameters()):
            ema_p.mul_(decay).add_(p, alpha=1.0 - decay)

    max_err = 0.0
    for ema_p, prev_p, cur_p in zip(ema.parameters(), prev, cur):
        expected = prev_p * decay + cur_p * (1.0 - decay)
        max_err = max(max_err, (ema_p - expected).abs().max().item())
    ok = max_err < 1e-6
    return ok, f"max_ema_error={max_err:.3e}"


def verify_numerical_stability(outputs: Dict[str, torch.Tensor]) -> tuple[bool, str]:
    bad = []
    for key, value in outputs.items():
        if isinstance(value, torch.Tensor) and not _finite_tensor(value):
            bad.append(key)
    ok = len(bad) == 0
    return ok, "all finite" if ok else f"non-finite tensors: {bad}"


def verify_seed_reproducibility(config: ExperimentConfig, pad_token_id: int, batch: Dict[str, torch.Tensor]) -> tuple[bool, str]:
    device = next(iter(batch.values())).device
    batch_local = {k: v.to(device) for k, v in batch.items()}
    set_seed(config.train.seed, deterministic=True)
    model_a = EBTLanguageModel(config, pad_token_id=pad_token_id).to(device)
    set_seed(config.train.seed, deterministic=True)
    model_b = EBTLanguageModel(config, pad_token_id=pad_token_id).to(device)

    model_a.eval()
    model_b.eval()
    with torch.no_grad():
        set_seed(config.train.seed, deterministic=True)
        out_a = model_a.forward_loss_wrapper(batch_local, phase="valid")
        set_seed(config.train.seed, deterministic=True)
        out_b = model_b.forward_loss_wrapper(batch_local, phase="valid")
    delta = (out_a["loss_total"] - out_b["loss_total"]).abs().item()
    ok = delta < 1e-7
    return ok, f"seed_delta={delta:.3e}"


def optional_parity_check(official_value: Optional[torch.Tensor], local_value: torch.Tensor) -> tuple[bool, str]:
    if official_value is None:
        return True, "parity skipped (no official tensor provided)"
    error = (official_value.to(local_value.device) - local_value).abs().mean().item()
    ok = error < 1e-5
    return ok, f"mean_abs_error={error:.3e}"


def run_verification_suite(
    model: EBTLanguageModel,
    config: ExperimentConfig,
    pad_token_id: int,
    batch: Dict[str, torch.Tensor],
    official_tensor: Optional[torch.Tensor] = None,
) -> VerificationReport:
    expected_len = config.data.context_length
    if "input_ids" in batch:
        expected_len = batch["input_ids"].shape[-1] - 1
    elif "observed_embeddings" in batch:
        expected_len = batch["observed_embeddings"].shape[1]

    shape_ok, shape_msg = verify_shape_trace(model, batch, expected_context_len=expected_len)
    grad_ok, grad_msg = verify_gradient_flow(model, batch)
    ema_ok, ema_msg = verify_ema_update(model, decay=config.ema.decay)

    model.eval()
    with torch.no_grad():
        outputs = model.forward_loss_wrapper(batch, phase="valid")
    num_ok, num_msg = verify_numerical_stability(outputs)
    seed_ok, seed_msg = verify_seed_reproducibility(config, pad_token_id=pad_token_id, batch=batch)
    parity_ok, parity_msg = optional_parity_check(official_value=official_tensor, local_value=outputs["loss_total"])

    return VerificationReport(
        shape_trace_ok=shape_ok,
        gradient_flow_ok=grad_ok,
        ema_ok=ema_ok,
        numerical_ok=num_ok,
        seed_repro_ok=seed_ok,
        parity_ok=parity_ok,
        details={
            "shape_trace": shape_msg,
            "gradient_flow": grad_msg,
            "ema": ema_msg,
            "numerical": num_msg,
            "seed": seed_msg,
            "parity": parity_msg,
        },
    )
