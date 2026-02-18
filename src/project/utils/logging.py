from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from torch.utils.tensorboard import SummaryWriter

from .dist import is_rank0


@dataclass
class TBLogger:
    writer: Optional[SummaryWriter]

    @classmethod
    def create(cls, log_dir: str) -> "TBLogger":
        if is_rank0():
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            return cls(writer=SummaryWriter(log_dir=log_dir))
        return cls(writer=None)

    def scalar(self, tag: str, value: float, step: int) -> None:
        if self.writer is not None:
            self.writer.add_scalar(tag, value, step)

    def scalars(self, prefix: str, values: Dict[str, float], step: int) -> None:
        if self.writer is None:
            return
        for key, value in values.items():
            self.writer.add_scalar(f"{prefix}/{key}", value, step)

    def flush(self) -> None:
        if self.writer is not None:
            self.writer.flush()

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
