from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor
from torch.utils.data import Dataset, random_split

from transformers import AutoTokenizer, DataCollatorWithPadding


class SyntheticTokenDataset(Dataset):
    def __init__(self, size: int, context_length: int, vocab_size: int) -> None:
        self.size = size
        self.context_length = context_length
        self.vocab_size = vocab_size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        _ = index
        tokens = torch.randint(0, self.vocab_size, (self.context_length + 1,))
        return {"input_ids": tokens}


class PrecomputedEmbeddingDataset(Dataset):
    """Dataset for precomputed observed embeddings -> EBT route.

    File format: torch.load(path) with keys:
    - observed_embeddings: Tensor [N, S, D]
    - target_ids: Tensor [N, S]
    """

    def __init__(self, path: str) -> None:
        payload = torch.load(path, map_location="cpu")
        self.observed_embeddings: Tensor = payload["observed_embeddings"].float()
        self.target_ids: Tensor = payload["target_ids"].long()

    def __len__(self) -> int:
        return self.observed_embeddings.shape[0]

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        return {
            "observed_embeddings": self.observed_embeddings[index],
            "target_ids": self.target_ids[index],
        }


class RawTextDataset(Dataset):
    def __init__(self, hf_dataset: Any, text_field: str, pretokenized: bool) -> None:
        self.ds = hf_dataset
        self.text_field = text_field
        self.pretokenized = pretokenized

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, index: int) -> Any:
        row = self.ds[index]
        if self.pretokenized:
            return {
                "input_ids": torch.tensor(row["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(row["attention_mask"], dtype=torch.long),
            }
        return row[self.text_field]


class TokenCollator:
    def __init__(
        self,
        tokenizer: AutoTokenizer,
        context_length: int,
        pretokenized: bool,
        replay_buffer: bool,
    ) -> None:
        self.tokenizer = tokenizer
        self.context_length = context_length
        self.pretokenized = pretokenized
        self.replay_buffer = replay_buffer
        self.pad_collator = DataCollatorWithPadding(
            tokenizer=tokenizer,
            return_tensors="pt",
            padding=("max_length" if replay_buffer else True),
            max_length=context_length + 1,
        )

    def __call__(self, batch: List[Any]) -> Dict[str, Tensor]:
        padding_mode: Any = "max_length" if self.replay_buffer else True
        if self.pretokenized:
            padded = self.pad_collator(batch)
            return {"input_ids": padded["input_ids"]}
        tokens = self.tokenizer(
            batch,
            return_tensors="pt",
            padding=padding_mode,
            truncation=True,
            max_length=self.context_length + 1,
        )
        return {"input_ids": tokens["input_ids"]}


def build_tokenizer(tokenizer_name: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, clean_up_tokenization_spaces=False)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def _load_hf_dataset(dataset_name: str, dataset_dir: str) -> Tuple[Any, str]:
    from datasets import load_dataset

    if dataset_name == "pajama":
        ds = load_dataset(
            "togethercomputer/RedPajama-Data-V2",
            "sample-100B",
            split="train",
            cache_dir=(dataset_dir or None),
            trust_remote_code=True,
        )
        return ds, "raw_content"
    if dataset_name == "fineweb":
        ds = load_dataset(
            "HuggingFaceFW/fineweb",
            "sample-100BT",
            split="train",
            cache_dir=(dataset_dir or None),
            trust_remote_code=True,
        )
        return ds, "text"
    raise ValueError(f"unsupported dataset_name: {dataset_name}")


def _pretokenize_if_needed(
    ds: Any,
    tokenizer: AutoTokenizer,
    context_length: int,
    save_path: Optional[Path],
) -> Any:
    from datasets import load_from_disk

    if save_path is not None and save_path.exists():
        return load_from_disk(str(save_path))

    def tokenize_fn(example: Dict[str, Any]) -> Dict[str, Any]:
        text = example.get("raw_content", example.get("text", ""))
        return tokenizer(text, padding=True, truncation=True, max_length=context_length + 1)

    tokenized = ds.map(tokenize_fn)
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask"])
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tokenized.save_to_disk(str(save_path))
    return tokenized


def build_train_val_datasets(config: Any, tokenizer: AutoTokenizer) -> Tuple[Dataset, Dataset, Optional[TokenCollator]]:
    if config.data.use_precomputed_embeddings:
        ds = PrecomputedEmbeddingDataset(config.data.precomputed_path)
        val_count = max(int(len(ds) * config.data.validation_split_pct), 1)
        train_count = max(len(ds) - val_count, 1)
        train_ds, val_ds = random_split(ds, [train_count, val_count])
        return train_ds, val_ds, None

    if config.data.synthetic_fallback or config.data.dataset_name == "nlp_synthetic":
        ds = SyntheticTokenDataset(
            size=config.data.synthetic_size,
            context_length=config.data.context_length,
            vocab_size=config.model.vocab_size,
        )
        val_count = max(int(len(ds) * config.data.validation_split_pct), 1)
        train_count = max(len(ds) - val_count, 1)
        train_ds, val_ds = random_split(ds, [train_count, val_count])
        return train_ds, val_ds, None

    raw_ds, _ = _load_hf_dataset(config.data.dataset_name, config.data.dataset_dir)
    text_field = "raw_content" if config.data.dataset_name == "pajama" else "text"

    if config.data.pretokenize_dataset:
        cache_base = Path(config.data.dataset_dir or ".") / f"{config.data.dataset_name}_preprocessed"
        cache_dir = cache_base / config.data.tokenizer_name.replace("/", "_") / f"max_length_{config.data.context_length + 1}"
        raw_ds = _pretokenize_if_needed(raw_ds, tokenizer, config.data.context_length, cache_dir)

    wrapped = RawTextDataset(raw_ds, text_field=text_field, pretokenized=config.data.pretokenize_dataset)
    val_count = max(int(len(wrapped) * config.data.validation_split_pct), 1)
    train_count = max(len(wrapped) - val_count, 1)
    train_ds, val_ds = random_split(wrapped, [train_count, val_count])
    collator = TokenCollator(
        tokenizer=tokenizer,
        context_length=config.data.context_length,
        pretokenized=config.data.pretokenize_dataset,
        replay_buffer=config.mcmc.replay_buffer,
    )
    return train_ds, val_ds, collator
