from __future__ import annotations

from dataclasses import asdict
import random
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn

from .blocks import EBTBackbone
from .config import ExperimentConfig, InferenceConfig
from .loss import aggregate_reconstruction_loss, cross_entropy_per_step


def _init_linear_xavier(module: nn.Linear, gain: float = 1.0) -> None:
    nn.init.xavier_normal_(module.weight)
    if gain != 1.0:
        module.weight.data.mul_(gain)
    if module.bias is not None:
        nn.init.constant_(module.bias, 0.0)


class CausalReplayBuffer:
    """Replay buffer for causal EBT training (Section 3.3, replay buffer regularization)."""

    def __init__(self, max_size: int, sample_size: int) -> None:
        self.max_size = max_size
        self.sample_size = sample_size
        self.buffer: List[Dict[str, Tensor]] = []

    def add(self, all_data: Tensor, predicted_outputs: Tensor) -> None:
        self.buffer.append({"all_data": all_data.detach().cpu(), "predicted_outputs": predicted_outputs.detach().cpu()})
        if len(self.buffer) > self.max_size:
            self.buffer.pop(0)

    def get_batch(self, all_data: Tensor) -> Tuple[Tensor, Optional[Tensor], Tensor]:
        fresh_inputs = all_data[:, :-1]
        fresh_targets = all_data[:, 1:]
        if not self.buffer:
            return fresh_inputs, None, fresh_targets

        count = min(self.sample_size, len(self.buffer))
        samples = random.sample(self.buffer, count)
        replay_inputs = torch.cat([s["all_data"][:, :-1] for s in samples], dim=0).to(all_data.device)
        replay_targets = torch.cat([s["all_data"][:, 1:] for s in samples], dim=0).to(all_data.device)
        replay_logits = torch.cat([s["predicted_outputs"] for s in samples], dim=0).to(all_data.device)

        combined_inputs = torch.cat([fresh_inputs, replay_inputs], dim=0)
        combined_targets = torch.cat([fresh_targets, replay_targets], dim=0)
        return combined_inputs, replay_logits, combined_targets


class EBTLanguageModel(nn.Module):
    """Autoregressive EBT with MCMC prediction updates.

    Eq. (1): y_{i+1} = y_i - alpha * dE/dy_i
    Eq. (2): optional Langevin noise for energy landscape exploration.
    """

    def __init__(self, config: ExperimentConfig, pad_token_id: int) -> None:
        super().__init__()
        self.config = config
        self.pad_token_id = pad_token_id

        self.vocab_size = config.model.vocab_size
        self.embedding_dim = config.model.embedding_dim

        self.embeddings = nn.Embedding(self.vocab_size, self.embedding_dim)
        self.vocab_to_embed = nn.Linear(self.vocab_size, self.embedding_dim, bias=False)
        _init_linear_xavier(self.vocab_to_embed)

        max_seq_len = config.model.max_seq_len + 2
        self.backbone = EBTBackbone(
            dim=config.model.embedding_dim,
            num_layers=config.model.num_layers,
            num_heads=config.model.num_heads,
            ffn_multiplier=config.model.ffn_dim_multiplier,
            norm_eps=config.model.norm_eps,
            max_seq_len=max_seq_len,
            use_rope=config.model.use_rope,
        )
        self.energy_head = nn.Linear(config.model.embedding_dim, 1, bias=False)
        _init_linear_xavier(self.energy_head)

        max_step_emb = max(8, config.mcmc.num_steps + config.mcmc.randomize_num_steps + 2)
        self.step_embedding = nn.Embedding(max_step_emb, config.model.embedding_dim)

        self.alpha = nn.Parameter(
            torch.tensor(float(config.mcmc.step_size)), requires_grad=config.mcmc.step_size_learnable
        )
        self.langevin_noise_std = nn.Parameter(torch.tensor(float(config.mcmc.langevin_noise)), requires_grad=False)

        self.softmax = nn.Softmax(dim=-1)
        self.log_softmax = nn.LogSoftmax(dim=-1)

        self.replay_buffer: Optional[CausalReplayBuffer] = None
        if config.mcmc.replay_buffer:
            sample_size = int(config.train.batch_size_per_device * config.mcmc.replay_buffer_batch_fraction)
            self.replay_buffer = CausalReplayBuffer(
                max_size=config.mcmc.replay_buffer_size,
                sample_size=max(sample_size, 1),
            )

    def _sample_initial_logits(self, batch: int, seq_len: int, device: torch.device) -> Tensor:
        scale = self.config.mcmc.gaussian_random_noise_scaling
        return torch.randn(batch, seq_len, self.vocab_size, device=device) * scale

    def _time_token(self, mcmc_step: int, batch_size: int, device: torch.device) -> Tensor:
        idx = torch.full((batch_size,), fill_value=mcmc_step, device=device, dtype=torch.long)
        return self.step_embedding(idx).unsqueeze(1)

    def _predicted_embeddings(self, predicted_logits: Tensor, already_normalized: bool = False) -> Tensor:
        if self.config.model.normalize_initial_condition:
            pred = predicted_logits if already_normalized else self.softmax(predicted_logits)
            if self.config.model.vocab_to_embed_uses_prob_dist:
                predicted_embeddings = torch.matmul(pred, self.embeddings.weight)
            else:
                predicted_embeddings = self.vocab_to_embed(pred)
        else:
            predicted_embeddings = self.vocab_to_embed(predicted_logits)
        return predicted_embeddings

    def _observed_embeddings(
        self,
        context_ids: Optional[Tensor],
        context_embeddings: Optional[Tensor],
    ) -> Tensor:
        if context_embeddings is not None:
            observed = context_embeddings
        elif context_ids is not None:
            observed = self.embeddings(context_ids)
        else:
            raise ValueError("either context_ids or context_embeddings must be provided")
        return observed

    def forward_energy(
        self,
        predicted_logits: Tensor,
        mcmc_step: int,
        context_ids: Optional[Tensor] = None,
        context_embeddings: Optional[Tensor] = None,
        already_normalized: bool = False,
    ) -> Tensor:
        observed = self._observed_embeddings(
            context_ids=context_ids,
            context_embeddings=context_embeddings,
        )
        predicted = self._predicted_embeddings(
            predicted_logits=predicted_logits,
            already_normalized=already_normalized,
        )

        # Official time-embed variant prepends a step token instead of additive step embeddings.
        if self.config.model.ebt_type == "time_embed":
            step_token = self._time_token(
                mcmc_step=mcmc_step,
                batch_size=observed.shape[0],
                device=observed.device,
            )
            observed = torch.cat([step_token, observed], dim=1)

        obs_len = observed.shape[1]
        pred_len = predicted.shape[1]
        obs_positions = torch.arange(obs_len, device=predicted.device)
        if self.config.model.ebt_type == "time_embed":
            # Match official RoPE offset where predicted stream starts after time + first observed.
            pred_positions = torch.arange(2, pred_len + 2, device=predicted.device)
        else:
            pred_positions = torch.arange(pred_len, device=predicted.device)
        obs_hidden, pred_hidden = self.backbone(
            observed=observed,
            predicted=predicted,
            obs_positions=obs_positions,
            pred_positions=pred_positions,
        )
        _ = obs_hidden  # retained for shape-trace parity checks.
        energies = self.energy_head(pred_hidden).squeeze(-1)
        return energies

    def _build_mcmc_schedule(self, no_randomness: bool) -> List[int]:
        schedule: List[int] = []
        base_steps = self.config.mcmc.num_steps
        random_extra = self.config.mcmc.randomize_num_steps
        min_steps = self.config.mcmc.randomize_num_steps_min if self.config.mcmc.randomize_num_steps_min > 0 else 1

        for step in range(base_steps):
            if random_extra > 0:
                if no_randomness:
                    repeats = random_extra + 1 if step == (base_steps - 1) else 1
                else:
                    repeats = random.randint(min_steps, random_extra + 1)
                schedule.extend([step] * repeats)
            else:
                schedule.append(step)
        return schedule

    def run_mcmc(
        self,
        context_ids: Optional[Tensor],
        context_embeddings: Optional[Tensor],
        learning: bool,
        no_randomness: bool,
        replay_buffer_logits: Optional[Tensor] = None,
        infer_override: Optional[InferenceConfig] = None,
        initial_logits: Optional[Tensor] = None,
    ) -> Tuple[List[Tensor], List[Tensor], Dict[str, Tensor]]:
        if context_ids is not None:
            batch_size, seq_len = context_ids.shape
            device = context_ids.device
        elif context_embeddings is not None:
            batch_size, seq_len = context_embeddings.shape[:2]
            device = context_embeddings.device
        else:
            raise ValueError("missing context inputs")

        if initial_logits is not None:
            if initial_logits.shape != (batch_size, seq_len, self.vocab_size):
                raise ValueError(
                    f"initial_logits shape mismatch: expected {(batch_size, seq_len, self.vocab_size)}, got {tuple(initial_logits.shape)}"
                )
            predicted = initial_logits.to(device).clone()
        else:
            predicted = self._sample_initial_logits(batch=batch_size, seq_len=seq_len, device=device)
        if replay_buffer_logits is not None:
            predicted[batch_size - replay_buffer_logits.shape[0] :] = replay_buffer_logits

        alpha = torch.clamp(self.alpha, min=1e-4)
        if infer_override is not None and infer_override.infer_ebt_num_steps > 0:
            schedule = list(range(infer_override.infer_ebt_num_steps))
        else:
            schedule = self._build_mcmc_schedule(no_randomness=no_randomness)

        if (not no_randomness) and self.config.mcmc.randomize_step_size_scale != 1.0:
            scale = self.config.mcmc.randomize_step_size_scale
            low = alpha / scale
            high = alpha * scale
            expanded = alpha.expand(batch_size, seq_len, 1)
            alpha_tensor = low + torch.rand_like(expanded) * (high - low)
        else:
            alpha_tensor = alpha

        noise_std = torch.clamp(self.langevin_noise_std, min=1e-6)
        if infer_override is not None and infer_override.infer_langevin_dynamics_noise > 0:
            noise_std = torch.tensor(float(infer_override.infer_langevin_dynamics_noise), device=device)

        logits_steps: List[Tensor] = []
        energy_steps: List[Tensor] = []
        trace: Dict[str, Tensor] = {}

        with torch.set_grad_enabled(True):
            for i, mcmc_step in enumerate(schedule):
                if self.config.mcmc.no_detach:
                    predicted = predicted.requires_grad_()
                else:
                    predicted = predicted.detach().requires_grad_()

                if (not no_randomness) and noise_std.detach().item() > 0:
                    predicted = predicted + torch.randn_like(predicted) * noise_std

                normalize_this_step = False
                if self.config.model.normalize_initial_condition:
                    if self.config.model.normalize_initial_condition_only_first_step:
                        normalize_this_step = mcmc_step == 0
                    else:
                        normalize_this_step = True

                if normalize_this_step:
                    predicted_for_energy = self.softmax(predicted)
                else:
                    predicted_for_energy = predicted

                energies = self.forward_energy(
                    predicted_logits=predicted_for_energy,
                    mcmc_step=mcmc_step,
                    context_ids=context_ids,
                    context_embeddings=context_embeddings,
                    already_normalized=normalize_this_step,
                )

                create_graph = learning and (not self.config.mcmc.truncate or i == (len(schedule) - 1))
                grads = torch.autograd.grad(energies.sum(), predicted_for_energy, create_graph=create_graph)[0]

                if torch.isnan(grads).any() or torch.isinf(grads).any():
                    raise ValueError("invalid gradients during MCMC")

                predicted = predicted_for_energy - alpha_tensor * grads
                logits_steps.append(predicted)
                energy_steps.append(energies)

        trace["mcmc_steps"] = torch.tensor(schedule, device=device)
        trace["context_len"] = torch.tensor(seq_len, device=device)
        trace["batch_size"] = torch.tensor(batch_size, device=device)
        return logits_steps, energy_steps, trace

    def _unpack_batch(self, batch: Dict[str, Tensor]) -> Tuple[Optional[Tensor], Optional[Tensor], Tensor, Optional[Tensor]]:
        input_ids = batch.get("input_ids")
        observed_embeddings = batch.get("observed_embeddings")

        if input_ids is not None:
            if input_ids.dim() == 3 and input_ids.shape[1] == 1:
                input_ids = input_ids.squeeze(1)
            context = input_ids[:, :-1]
            targets = input_ids[:, 1:]
            return context, None, targets, input_ids

        if observed_embeddings is not None:
            targets = batch["target_ids"]
            return None, observed_embeddings, targets, None

        raise ValueError("batch must contain input_ids or observed_embeddings")

    def forward_loss_wrapper(self, batch: Dict[str, Tensor], phase: str) -> Dict[str, Tensor]:
        no_randomness = phase != "train"
        context_ids, context_embeddings, targets, all_tokens = self._unpack_batch(batch)

        replay_logits: Optional[Tensor] = None
        if phase == "train" and self.replay_buffer is not None and all_tokens is not None:
            context_ids, replay_logits, targets = self.replay_buffer.get_batch(all_tokens)
            context_embeddings = None

        logits_steps, energy_steps, trace = self.run_mcmc(
            context_ids=context_ids,
            context_embeddings=context_embeddings,
            learning=(phase == "train"),
            no_randomness=no_randomness,
            replay_buffer_logits=replay_logits,
        )

        if phase == "train" and self.replay_buffer is not None and all_tokens is not None:
            fresh_count = all_tokens.shape[0]
            self.replay_buffer.add(all_data=all_tokens, predicted_outputs=logits_steps[-1][:fresh_count])

        step_losses = cross_entropy_per_step(
            logits_steps=logits_steps,
            targets=targets,
            pad_token_id=self.pad_token_id,
        )
        reconstruction_loss, final_step_loss, perplexity = aggregate_reconstruction_loss(
            step_losses=step_losses,
            truncate=self.config.mcmc.truncate,
        )

        loss_total = reconstruction_loss
        initial_energy = energy_steps[0].mean().detach()
        final_energy = energy_steps[-1].mean().detach()

        return {
            "loss_total": loss_total,
            "loss_term": reconstruction_loss,
            "loss_term_reconstruction": reconstruction_loss.detach(),
            "loss_initial_step": final_step_loss,
            "perplexity": perplexity,
            "initial_pred_energy": initial_energy,
            "final_pred_energy": final_energy,
            "initial_final_energy_gap": initial_energy - final_energy,
            "shape_trace_context_len": trace["context_len"].float(),
        }

    @torch.no_grad()
    def predict_next_logits(self, context_ids: Tensor, infer_cfg: InferenceConfig) -> Tuple[Tensor, Tensor]:
        generated_logits: List[Tensor] = []
        generated_energies: List[Tensor] = []
        num_samples = max(infer_cfg.infer_generated_samples, 1)

        for _ in range(num_samples):
            logits_steps, energy_steps, _ = self.run_mcmc(
                context_ids=context_ids,
                context_embeddings=None,
                learning=False,
                no_randomness=False,
                infer_override=infer_cfg,
            )
            generated_logits.append(logits_steps[-1])
            generated_energies.append(energy_steps[-1])

        if num_samples == 1:
            return generated_logits[0], generated_energies[0]

        logits_stack = torch.stack(generated_logits, dim=1)
        energy_stack = torch.stack(generated_energies, dim=1)
        if infer_cfg.infer_energy_sampling_technique == "max":
            best = energy_stack.argmax(dim=1)
        else:
            best = energy_stack.argmin(dim=1)

        b = torch.arange(context_ids.shape[0], device=context_ids.device).unsqueeze(-1)
        s = torch.arange(context_ids.shape[1], device=context_ids.device).unsqueeze(0)
        best_logits = logits_stack[b, best, s, :]
        best_energy = energy_stack[b, best, s]
        return best_logits, best_energy
