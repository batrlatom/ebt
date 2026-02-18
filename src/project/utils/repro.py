from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch

from ..config import ExperimentConfig


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run_git(args: list[str], repo_root: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(["git", *args], cwd=str(repo_root), stderr=subprocess.DEVNULL, text=True)
        value = out.strip()
        return value if value else None
    except Exception:
        return None


def _sha256_file(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_git_metadata(repo_root: Path) -> Dict[str, Optional[str]]:
    commit = _run_git(["rev-parse", "HEAD"], repo_root)
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], repo_root)
    status = _run_git(["status", "--porcelain"], repo_root)
    if commit is None and branch is None and status is None:
        diff_state = "unknown"
    else:
        diff_state = "clean" if status in (None, "") else "dirty"
    return {
        "git_commit": commit,
        "git_branch": branch,
        "git_diff_status": diff_state,
    }


def collect_dataset_metadata(config: ExperimentConfig, repo_root: Path) -> Dict[str, Any]:
    dataset_version_map = {
        "pajama": "RedPajama-Data-V2/sample-100B",
        "fineweb": "FineWeb/sample-100BT",
        "nlp_synthetic": "synthetic-v1",
    }
    dataset_name = config.data.dataset_name
    if config.data.synthetic_fallback:
        dataset_name = "nlp_synthetic"

    checksum: Optional[str] = None
    if config.data.use_precomputed_embeddings and config.data.precomputed_path:
        checksum = _sha256_file(Path(config.data.precomputed_path))
    elif dataset_name == "nlp_synthetic":
        payload = {
            "synthetic_size": config.data.synthetic_size,
            "context_length": config.data.context_length,
            "vocab_size": config.model.vocab_size,
        }
        checksum = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    return {
        "dataset_name": dataset_name,
        "dataset_version": dataset_version_map.get(dataset_name, "unknown"),
        "dataset_split_definition": {
            "source_split": "train",
            "validation_split_pct": config.data.validation_split_pct,
        },
        "preprocessing_pipeline_version": "tokenizer+truncate+padding:v1",
        "preprocessing": {
            "tokenizer": config.data.tokenizer_name,
            "max_length": config.data.context_length + 1,
            "pretokenize_dataset": config.data.pretokenize_dataset,
            "use_precomputed_embeddings": config.data.use_precomputed_embeddings,
        },
        "dataset_checksum": checksum,
        "dataset_dir": str((repo_root / config.data.dataset_dir).resolve()) if config.data.dataset_dir else "",
    }


def collect_environment_metadata(device: torch.device) -> Dict[str, Any]:
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_type = torch.cuda.get_device_name(0) if gpu_count > 0 else "cpu"
    return {
        "python_version": sys.version.split(" ")[0],
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_type": gpu_type,
        "num_gpus": gpu_count,
        "cpu_type": platform.processor() or platform.machine(),
        "os": platform.platform(),
        "device": str(device),
    }


def make_worker_init_fn(base_seed: int, rank: int) -> Callable[[int], None]:
    def _init_fn(worker_id: int) -> None:
        worker_seed = base_seed + (rank * 1000) + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed % (2**32))
        torch.manual_seed(worker_seed)

    return _init_fn


def capture_rng_states() -> Dict[str, Any]:
    return {
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_cpu_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def default_run_dir(experiment_name: str, base_dir: str = "runs", timestamp: Optional[str] = None) -> Path:
    run_ts = timestamp or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return Path(base_dir) / experiment_name / run_ts


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def update_json(path: Path, patch: Dict[str, Any]) -> None:
    existing: Dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
    existing.update(patch)
    write_json(path, existing)


def build_run_metadata(
    config: ExperimentConfig,
    repo_root: Path,
    rank: int,
    world_size: int,
    device: torch.device,
    start_time_utc: str,
    effective_batch_size: int,
    amp_enabled: bool,
) -> Dict[str, Any]:
    git_meta = collect_git_metadata(repo_root)
    requirements_hash = _sha256_file(repo_root / "requirements.txt")
    dataset_info = collect_dataset_metadata(config, repo_root)
    env = collect_environment_metadata(device)

    return {
        "schema_version": "1.0",
        "code_versioning": {
            **git_meta,
            "requirements_sha256": requirements_hash,
            "repo_root": str(repo_root),
        },
        "configuration": {
            "variant_name": config.train.run_name,
            "config": asdict(config),
        },
        "dataset_info": dataset_info,
        "environment": env,
        "seeds": {
            "config_seed": config.train.seed,
            "runtime_seed": config.train.seed + rank,
            "dataloader_worker_seed_rule": "seed + rank*1000 + worker_id",
            "world_size": world_size,
            "rank": rank,
        },
        "training_runtime": {
            "start_time_utc": start_time_utc,
            "end_time_utc": None,
            "total_steps": 0,
            "effective_batch_size": effective_batch_size,
            "amp_enabled": amp_enabled,
        },
    }


def finalize_run_metadata(
    metadata_path: Path,
    *,
    end_time_utc: str,
    total_steps: int,
    total_micro_steps: int,
    effective_batch_size: int,
    amp_enabled: bool,
) -> None:
    existing: Dict[str, Any] = {}
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)

    runtime = existing.get("training_runtime", {})
    runtime.update(
        {
            "end_time_utc": end_time_utc,
            "total_steps": total_steps,
            "total_micro_steps": total_micro_steps,
            "effective_batch_size": effective_batch_size,
            "amp_enabled": amp_enabled,
        }
    )
    existing["training_runtime"] = runtime
    write_json(metadata_path, existing)


class JsonlMetricLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, row: Dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True))
            f.write("\n")


def write_reproduce_script(run_dir: Path, config_snapshot_path: Path) -> Path:
    script_path = run_dir / "reproduce.sh"
    command = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "",
            f'python main.py train --config "{config_snapshot_path}"',
            "",
        ]
    )
    script_path.write_text(command, encoding="utf-8")
    script_path.chmod(0o755)
    return script_path
