"""py-gpt: a small, from-scratch GPT implementation in PyTorch."""

from .config import MODEL_PRESETS, GPTConfig, TrainConfig, resolve_model_config
from .model import GPT
from .tokenizer import (
    DEFAULT_ENCODING,
    Tokenizer,
    get_tokenizer,
    load_tokenizer,
    save_tokenizer,
    tokenizer_from_dict,
)

__version__ = "0.1.0"

__all__ = [
    "GPT",
    "GPTConfig",
    "TrainConfig",
    "MODEL_PRESETS",
    "resolve_model_config",
    "Tokenizer",
    "DEFAULT_ENCODING",
    "get_tokenizer",
    "save_tokenizer",
    "load_tokenizer",
    "tokenizer_from_dict",
    "main",
]


def main() -> int:
    from .cli import main as cli_main

    return cli_main()
