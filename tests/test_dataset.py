from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from src.project.config import ExperimentConfig
from src.project.dataset import (
    PrecomputedEmbeddingDataset,
    RawTextDataset,
    SyntheticTokenDataset,
    build_train_val_datasets,
)


def _test_config() -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.model.vocab_size = 64
    cfg.model.embedding_dim = 16
    cfg.data.context_length = 8
    cfg.data.validation_split_pct = 0.2
    cfg.data.synthetic_fallback = True
    cfg.data.synthetic_size = 20
    cfg.data.num_workers = 0
    cfg.data.pin_memory = False
    cfg.train.batch_size_per_device = 4
    cfg.train.device = "cpu"
    return cfg


def test_synthetic_token_dataset_shapes_and_range() -> None:
    ds = SyntheticTokenDataset(size=5, context_length=8, vocab_size=64)
    sample = ds[0]
    assert "input_ids" in sample
    assert sample["input_ids"].shape == (9,)
    assert sample["input_ids"].dtype == torch.long
    assert int(sample["input_ids"].max()) < 64
    assert int(sample["input_ids"].min()) >= 0


def test_build_train_val_datasets_synthetic_branch() -> None:
    cfg = _test_config()
    train_ds, val_ds, collator = build_train_val_datasets(cfg, tokenizer=None)
    assert collator is None
    assert len(train_ds) + len(val_ds) == cfg.data.synthetic_size
    assert len(train_ds) > 0
    assert len(val_ds) > 0

    loader = DataLoader(train_ds, batch_size=4, shuffle=False)
    batch = next(iter(loader))
    assert batch["input_ids"].shape[1] == cfg.data.context_length + 1


def test_precomputed_embedding_dataset_and_split(tmp_path) -> None:
    n, seq, dim, vocab = 10, 6, 12, 23
    payload = {
        "observed_embeddings": torch.randn(n, seq, dim),
        "target_ids": torch.randint(0, vocab, (n, seq)),
    }
    p = tmp_path / "precomputed.pt"
    torch.save(payload, p)

    ds = PrecomputedEmbeddingDataset(str(p))
    row = ds[0]
    assert row["observed_embeddings"].shape == (seq, dim)
    assert row["target_ids"].shape == (seq,)
    assert row["target_ids"].dtype == torch.long

    cfg = _test_config()
    cfg.data.synthetic_fallback = False
    cfg.data.use_precomputed_embeddings = True
    cfg.data.precomputed_path = str(p)
    cfg.data.validation_split_pct = 0.3

    train_ds, val_ds, collator = build_train_val_datasets(cfg, tokenizer=None)
    assert collator is None
    assert len(train_ds) + len(val_ds) == n
    assert len(train_ds) > 0
    assert len(val_ds) > 0


def test_raw_text_dataset_modes() -> None:
    plain_rows = [{"raw_content": "hello world"}, {"raw_content": "another row"}]
    ds_plain = RawTextDataset(hf_dataset=plain_rows, text_field="raw_content", pretokenized=False)
    assert ds_plain[0] == "hello world"

    token_rows = [{"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}]
    ds_tok = RawTextDataset(hf_dataset=token_rows, text_field="raw_content", pretokenized=True)
    out = ds_tok[0]
    assert out["input_ids"].dtype == torch.long
    assert out["attention_mask"].dtype == torch.long
