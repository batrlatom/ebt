from __future__ import annotations

from pathlib import Path
import time
from dataclasses import asdict
from typing import Callable, Dict, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from .config import ExperimentConfig
from .dataset import build_tokenizer, build_train_val_datasets
from .model import EBTLanguageModel
from .optim import build_optimizer_and_scheduler
from .utils.checkpoint import save_checkpoint
from .utils.dist import all_reduce_mean, barrier, init_distributed, is_rank0
from .utils.logging import TBLogger
from .utils.repro import (
    JsonlMetricLogger,
    build_run_metadata,
    capture_rng_states,
    default_run_dir,
    finalize_run_metadata,
    make_worker_init_fn,
    utc_now_iso,
    write_json,
    write_reproduce_script,
)
from .utils.seed import set_seed
from .utils.verify import run_verification_suite


def _infer_amp_dtype(name: str) -> Optional[torch.dtype]:
    lowered = name.lower()
    if lowered in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if lowered in {"fp16", "float16", "16"}:
        return torch.float16
    return None


def _to_device(batch: Dict[str, Tensor], device: torch.device) -> Dict[str, Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _build_dataloaders(
    config: ExperimentConfig,
    rank: int,
    world_size: int,
    worker_init_fn: Optional[Callable[[int], None]] = None,
) -> Tuple[DataLoader, DataLoader, int]:
    tokenizer = build_tokenizer(config.data.tokenizer_name)
    config.model.vocab_size = len(tokenizer)
    config.model.max_seq_len = config.data.context_length

    train_ds, val_ds, collator = build_train_val_datasets(config, tokenizer)

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    )
    val_sampler = (
        DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.train.batch_size_per_device,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        collate_fn=collator,
        worker_init_fn=worker_init_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.train.batch_size_per_device,
        shuffle=False,
        sampler=val_sampler,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        collate_fn=collator,
        worker_init_fn=worker_init_fn,
        drop_last=False,
    )
    return train_loader, val_loader, tokenizer.pad_token_id


def _update_ema(model: nn.Module, ema_model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.mul_(decay).add_(p, alpha=1.0 - decay)


def _grad_norm(model: nn.Module) -> float:
    total = torch.zeros((), device=next(model.parameters()).device)
    for p in model.parameters():
        if p.grad is None:
            continue
        total = total + p.grad.detach().pow(2).sum()
    return torch.sqrt(total).item()


def evaluate(model: nn.Module, val_loader: DataLoader, device: torch.device, max_batches: int = 0) -> Dict[str, float]:
    model.eval()
    agg_loss = torch.zeros((), device=device)
    agg_ppl = torch.zeros((), device=device)
    count = 0
    with torch.no_grad():
        for idx, batch in enumerate(val_loader):
            if max_batches > 0 and idx >= max_batches:
                break
            batch = _to_device(batch, device)
            outputs = model.forward_loss_wrapper(batch, phase="valid")
            agg_loss = agg_loss + outputs["loss_total"].detach()
            agg_ppl = agg_ppl + outputs["perplexity"].detach()
            count += 1

    count_tensor = torch.tensor(float(max(count, 1)), device=device)
    loss = agg_loss / count_tensor
    ppl = agg_ppl / count_tensor

    loss = all_reduce_mean(loss)
    ppl = all_reduce_mean(ppl)
    return {"loss_total": float(loss.item()), "perplexity": float(ppl.item())}


def train(config: ExperimentConfig) -> Dict[str, float]:
    rank, world_size, local_rank = init_distributed(config.train.device)
    device = torch.device(config.train.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        device = torch.device(f"cuda:{local_rank}")

    set_seed(config.train.seed + rank, deterministic=config.train.deterministic)
    worker_init_fn = make_worker_init_fn(config.train.seed, rank)

    train_loader, val_loader, pad_token_id = _build_dataloaders(
        config,
        rank=rank,
        world_size=world_size,
        worker_init_fn=worker_init_fn,
    )
    model = EBTLanguageModel(config=config, pad_token_id=pad_token_id).to(device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config)

    ema_model: Optional[EBTLanguageModel] = None
    if config.ema.enabled:
        ema_model = EBTLanguageModel(config=config, pad_token_id=pad_token_id).to(device)
        ema_model.load_state_dict(model.state_dict())
        ema_model.eval()

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=False)

    raw_model = model.module if isinstance(model, DDP) else model
    amp_dtype = _infer_amp_dtype(config.optim.amp_dtype)
    use_amp = amp_dtype is not None and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    train_start_wall = time.time()
    start_time_utc = utc_now_iso()
    accum = max(config.optim.accumulate_grad_batches, 1)
    effective_batch_size = config.train.batch_size_per_device * world_size * accum

    run_dir = default_run_dir(config.train.run_name)
    log_dir = run_dir / "tensorboard"
    ckpt_dir = run_dir / "checkpoints"
    tb = TBLogger.create(str(log_dir))

    run_metadata_path = run_dir / "run_metadata.json"
    train_metrics_logger: Optional[JsonlMetricLogger] = None
    eval_metrics_logger: Optional[JsonlMetricLogger] = None
    git_commit: Optional[str] = None
    if is_rank0():
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        config_snapshot_path = run_dir / "config_snapshot.json"
        write_json(config_snapshot_path, asdict(config))
        write_reproduce_script(run_dir=run_dir, config_snapshot_path=config_snapshot_path)

        run_metadata = build_run_metadata(
            config=config,
            repo_root=Path.cwd(),
            rank=rank,
            world_size=world_size,
            device=device,
            start_time_utc=start_time_utc,
            effective_batch_size=effective_batch_size,
            amp_enabled=use_amp,
        )
        git_commit = run_metadata.get("code_versioning", {}).get("git_commit")
        write_json(run_metadata_path, run_metadata)
        train_metrics_logger = JsonlMetricLogger(run_dir / "training_metrics.jsonl")
        eval_metrics_logger = JsonlMetricLogger(run_dir / "evaluation_metrics.jsonl")

    model.train()
    optimizer.zero_grad(set_to_none=True)

    global_step = 0
    optimizer_step = 0

    if config.train.dry_run:
        batch = next(iter(train_loader))
        batch = _to_device(batch, device)
        report = run_verification_suite(raw_model, config, pad_token_id=pad_token_id, batch=batch)
        if is_rank0():
            for key, msg in report.details.items():
                print(f"[verify] {key}: {msg}")
            print(f"[verify] all_passed={report.all_passed()}")

    train_iter = iter(train_loader)
    while optimizer_step < config.optim.max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            if isinstance(train_loader.sampler, DistributedSampler):
                train_loader.sampler.set_epoch(optimizer_step)
            train_iter = iter(train_loader)
            batch = next(train_iter)

        step_start = time.time()
        batch = _to_device(batch, device)

        autocast_ctx = (
            torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp) if use_amp else torch.autocast(device_type="cpu", enabled=False)
        )
        with autocast_ctx:
            outputs = model.forward_loss_wrapper(batch, phase="train")
            loss = outputs["loss_total"] / accum

        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()
        global_step += 1

        if global_step % accum == 0:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            grad_norm = _grad_norm(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.optim.grad_clip_norm)

            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            optimizer_step += 1

            if ema_model is not None:
                _update_ema(raw_model, ema_model, decay=config.ema.decay)

            elapsed = max(time.time() - step_start, 1e-6)
            batch_tokens = 0
            if "input_ids" in batch:
                batch_tokens = int(batch["input_ids"].numel())
            elif "observed_embeddings" in batch:
                batch_tokens = int(batch["observed_embeddings"].shape[0] * batch["observed_embeddings"].shape[1])
            throughput = batch_tokens / elapsed
            lr = optimizer.param_groups[-1]["lr"]
            mem_gb = (
                torch.cuda.max_memory_allocated(device=device) / (1024**3)
                if device.type == "cuda"
                else 0.0
            )

            if optimizer_step % config.train.log_every_n_steps == 0:
                loss_total = all_reduce_mean(outputs["loss_total"].detach())
                loss_term = all_reduce_mean(outputs["loss_term"].detach())
                ppl = all_reduce_mean(outputs["perplexity"].detach())
                if is_rank0():
                    loss_total_value = float(loss_total.item())
                    loss_term_value = float(loss_term.item())
                    ppl_value = float(ppl.item())
                    tb.scalar("train/loss_total", float(loss_total.item()), optimizer_step)
                    tb.scalar("train/loss_term", float(loss_term.item()), optimizer_step)
                    tb.scalar("train/perplexity", float(ppl.item()), optimizer_step)
                    tb.scalar("train/lr", float(lr), optimizer_step)
                    tb.scalar("train/grad_norm", float(grad_norm), optimizer_step)
                    tb.scalar("train/throughput_tokens_per_sec", float(throughput), optimizer_step)
                    tb.scalar("train/gpu_mem_gb", float(mem_gb), optimizer_step)
                    if train_metrics_logger is not None:
                        train_metrics_logger.append(
                            {
                                "step": optimizer_step,
                                "loss_total": loss_total_value,
                                "loss_terms": {"loss_term": loss_term_value},
                                "perplexity": ppl_value,
                                "lr": float(lr),
                                "throughput": float(throughput),
                            }
                        )

            if optimizer_step % config.train.eval_every_n_steps == 0:
                eval_stats = evaluate(model, val_loader, device, max_batches=0 if not config.train.dry_run else 1)
                if is_rank0():
                    tb.scalar("eval/loss_total", eval_stats["loss_total"], optimizer_step)
                    tb.scalar("eval/perplexity", eval_stats["perplexity"], optimizer_step)
                    if eval_metrics_logger is not None:
                        for metric_name, value in eval_stats.items():
                            eval_metrics_logger.append(
                                {
                                    "epoch": optimizer_step,
                                    "dataset": config.data.dataset_name,
                                    "metric_name": metric_name,
                                    "value": float(value),
                                }
                            )
                model.train()

            if optimizer_step % config.train.save_every_n_steps == 0 and is_rank0():
                ckpt_path = ckpt_dir / f"step_{optimizer_step:07d}.pt"
                ema_state = ema_model.state_dict() if ema_model is not None else None
                save_checkpoint(
                    path=str(ckpt_path),
                    model=raw_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=optimizer_step,
                    config_dict=asdict(config),
                    ema_state=ema_state,
                    rng_state=capture_rng_states(),
                    git_commit=git_commit,
                )

            if config.train.dry_run and optimizer_step >= 1:
                break

        if config.train.dry_run and optimizer_step >= 1:
            break

    barrier()
    final_stats = evaluate(model, val_loader, device, max_batches=1 if config.train.dry_run else 0)
    if is_rank0():
        tb.scalar("final/loss_total", final_stats["loss_total"], optimizer_step)
        tb.scalar("final/perplexity", final_stats["perplexity"], optimizer_step)
        if eval_metrics_logger is not None:
            for metric_name, value in final_stats.items():
                eval_metrics_logger.append(
                    {
                        "epoch": optimizer_step,
                        "dataset": config.data.dataset_name,
                        "metric_name": metric_name,
                        "value": float(value),
                    }
                )
        finalize_run_metadata(
            metadata_path=run_metadata_path,
            end_time_utc=utc_now_iso(),
            total_steps=optimizer_step,
            total_micro_steps=global_step,
            effective_batch_size=effective_batch_size,
            amp_enabled=use_amp,
        )
        tb.flush()
        tb.close()

    return final_stats
