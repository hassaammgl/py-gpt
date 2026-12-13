"""Reading ``data/*.txt`` and preparing binary token files for training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .tokenizer import (
    DEFAULT_ENCODING,
    Tokenizer,
    get_tokenizer,
    load_tokenizer,
    save_tokenizer,
)

SEPARATOR = "\n\n"
META_FILE = "meta.json"
TOKENIZER_FILE = "tokenizer.json"


def find_text_files(data_dir: str | Path) -> list[Path]:
    """Return every ``.txt`` file under ``data_dir`` (recursively, sorted)."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"data directory not found: {data_dir}. Create it and add .txt files."
        )
    files = sorted(p for p in data_dir.rglob("*.txt") if p.is_file())
    if not files:
        raise FileNotFoundError(
            f"no .txt files found under {data_dir}. Add some training text first."
        )
    return files


def read_corpus(files: list[Path]) -> str:
    """Concatenate the files in order with a blank line in between."""
    return SEPARATOR.join(
        path.read_text(encoding="utf-8", errors="replace") for path in files
    )


def prepare_dataset(
    *,
    data_dir: str | Path = "data",
    out_dir: str | Path = "data/prepared",
    encoding: str = DEFAULT_ENCODING,
    val_fraction: float = 0.1,
    max_chars: int | None = None,
    verbose: bool = True,
) -> dict:
    """Tokenize the corpus and write ``train.bin``, ``val.bin`` and metadata."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")

    files = find_text_files(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"found {len(files)} .txt file(s) under {data_dir}")
        for path in files:
            print(f"  {path}")

    text = read_corpus(files)
    if max_chars is not None and len(text) > max_chars:
        if verbose:
            print(f"truncating corpus to {max_chars:,} characters")
        text = text[:max_chars]

    if len(text.strip()) < 100:
        raise ValueError(
            "the corpus is too small to train on (less than 100 non-space characters)"
        )

    tokenizer = get_tokenizer(encoding)
    if verbose:
        print(
            f"tokenizing with tiktoken {tokenizer.encoding_name} "
            f"(vocab size {tokenizer.vocab_size:,})..."
        )

    ids = tokenizer.encode(text)
    total = len(ids)
    split = int(total * (1.0 - val_fraction))
    if split < 2 or total - split < 2:
        raise ValueError(
            "not enough tokens to create a train/val split; add more text or "
            "lower val_fraction"
        )

    dtype = np.uint16 if tokenizer.vocab_size < 2**16 else np.uint32
    np.asarray(ids[:split], dtype=dtype).tofile(out_path / "train.bin")
    np.asarray(ids[split:], dtype=dtype).tofile(out_path / "val.bin")
    save_tokenizer(tokenizer, out_path / TOKENIZER_FILE)

    meta = {
        "tokenizer": tokenizer.kind,
        "encoding": tokenizer.encoding_name,
        "vocab_size": tokenizer.vocab_size,
        "dtype": dtype.name,
        "total_tokens": total,
        "train_tokens": split,
        "val_tokens": total - split,
        "val_fraction": val_fraction,
        "characters": len(text),
        "files": [str(path) for path in files],
    }
    (out_path / META_FILE).write_text(json.dumps(meta, indent=2))

    if verbose:
        print(f"\nprepared dataset in {out_path}")
        print(
            f"  tokenizer: {meta['tokenizer']} ({meta['encoding']}) | "
            f"vocab size: {meta['vocab_size']:,}"
        )
        print(f"  train tokens: {meta['train_tokens']:,}")
        print(f"  val tokens:   {meta['val_tokens']:,}")
    return meta


def load_prepared_meta(prepared_dir: str | Path = "data/prepared") -> dict:
    path = Path(prepared_dir) / META_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m py_gpt prepare` first."
        )
    return json.loads(path.read_text())


def load_prepared_tokenizer(prepared_dir: str | Path = "data/prepared") -> Tokenizer:
    return load_tokenizer(Path(prepared_dir) / TOKENIZER_FILE)


class BinaryDataset:
    """Memory-mapped array of token ids with ``(x, y)`` batch sampling."""

    def __init__(self, path: str | Path, dtype: np.dtype | str = np.uint16):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(
                f"{self.path} not found. Run `python -m py_gpt prepare` first."
            )
        self.dtype = np.dtype(dtype)
        self.data = np.memmap(self.path, dtype=self.dtype, mode="r")

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def get_batch(
        self,
        block_size: int,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(self)
        if n <= block_size:
            raise ValueError(
                f"{self.path} has {n} tokens, which is not more than block_size={block_size}"
            )

        starts = torch.randint(0, n - block_size, (batch_size,)).tolist()
        x = np.stack([self.data[i : i + block_size] for i in starts]).astype(np.int64)
        y = np.stack(
            [self.data[i + 1 : i + 1 + block_size] for i in starts]
        ).astype(np.int64)

        x_t = torch.from_numpy(x)
        y_t = torch.from_numpy(y)
        if device.type == "cuda":
            return (
                x_t.pin_memory().to(device, non_blocking=True),
                y_t.pin_memory().to(device, non_blocking=True),
            )
        return x_t.to(device), y_t.to(device)
