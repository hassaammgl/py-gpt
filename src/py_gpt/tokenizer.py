"""GPT tokenizer backed by ``tiktoken``.

By default the GPT-2 BPE encoding (``gpt2``, 50257 tokens) is used, which is the
same vocabulary GPT-2 was trained with. Any other tiktoken encoding can be
selected with ``--encoding`` (e.g. ``cl100k_base`` for GPT-4 style tokenization).

The encoding name is stored in the prepared dataset metadata and inside every
checkpoint, so training and sampling always agree on the vocabulary.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import tiktoken

DEFAULT_ENCODING = "gpt2"


class Tokenizer:
    """Thin wrapper around :mod:`tiktoken` with JSON (de)serialisation."""

    kind = "tiktoken"

    def __init__(self, encoding_name: str = DEFAULT_ENCODING):
        self.encoding_name = encoding_name
        self.encoding = tiktoken.get_encoding(encoding_name)

    @property
    def vocab_size(self) -> int:
        return self.encoding.n_vocab

    def encode(self, text: str) -> list[int]:
        # Arbitrary training text may contain special-token strings; encode them
        # instead of raising so no input crashes the preparation step.
        return self.encoding.encode(text, disallowed_special=())

    def decode(self, ids: Sequence[int]) -> str:
        return self.encoding.decode(list(ids))

    def to_dict(self) -> dict:
        return {"kind": self.kind, "encoding": self.encoding_name}


def get_tokenizer(encoding_name: str = DEFAULT_ENCODING) -> Tokenizer:
    """Build a tokenizer, raising a readable error for unknown encodings."""
    try:
        return Tokenizer(encoding_name)
    except ValueError as exc:
        raise ValueError(
            f"unknown tiktoken encoding {encoding_name!r}. "
            "Try gpt2, cl100k_base, p50k_base or o200k_base."
        ) from exc


def tokenizer_from_dict(values: dict) -> Tokenizer:
    if values.get("kind") != Tokenizer.kind:
        raise ValueError(f"unknown tokenizer payload: {values!r}")
    return get_tokenizer(values.get("encoding", DEFAULT_ENCODING))


def save_tokenizer(tokenizer: Tokenizer, path: str | Path) -> None:
    Path(path).write_text(json.dumps(tokenizer.to_dict()))


def load_tokenizer(path: str | Path) -> Tokenizer:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"tokenizer not found at {path}. Run `python -m py_gpt prepare` first."
        )
    return tokenizer_from_dict(json.loads(path.read_text()))
