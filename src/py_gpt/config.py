"""Configuration objects and model presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass
class GPTConfig:
    """Architecture hyper-parameters of the decoder-only transformer."""

    block_size: int = 256
    vocab_size: int = 100277
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    bias: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "GPTConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in values.items() if k in known})


@dataclass
class TrainConfig:
    """Everything that controls a training run."""

    # data / output
    prepared_dir: str = "data/prepared"
    out_dir: str = "out"

    # optimization
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    max_steps: int = 3000
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 100
    min_lr_ratio: float = 0.1

    # bookkeeping
    eval_interval: int = 250
    eval_batches: int = 50
    log_interval: int = 10
    save_interval: int = 1000

    # system
    device: str = "auto"  # auto | cpu | cuda | mps
    dtype: str = "auto"  # auto | float32 | float16 | bfloat16
    compile: bool = False
    seed: int = 1337

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Small starting points. The vocab size is always replaced by the value found in
# data/prepared/meta.json, so the numbers here are only placeholders.
MODEL_PRESETS: dict[str, GPTConfig] = {
    "tiny": GPTConfig(block_size=128, n_layer=4, n_head=4, n_embd=128),
    "small": GPTConfig(block_size=256, n_layer=6, n_head=6, n_embd=384, dropout=0.1),
    "medium": GPTConfig(block_size=512, n_layer=8, n_head=8, n_embd=512, dropout=0.1),
    "gpt2-124m": GPTConfig(block_size=1024, n_layer=12, n_head=12, n_embd=768, dropout=0.1),
}


def resolve_model_config(
    preset: str = "tiny",
    *,
    vocab_size: int | None = None,
    block_size: int | None = None,
    dropout: float | None = None,
) -> GPTConfig:
    """Return a copy of ``preset`` with optional overrides applied."""
    if preset not in MODEL_PRESETS:
        available = ", ".join(sorted(MODEL_PRESETS))
        raise ValueError(f"unknown preset {preset!r}; available: {available}")
    cfg = MODEL_PRESETS[preset]
    values = cfg.to_dict()
    if vocab_size is not None:
        values["vocab_size"] = vocab_size
    if block_size is not None:
        values["block_size"] = block_size
    if dropout is not None:
        values["dropout"] = dropout
    if values["n_embd"] % values["n_head"] != 0:
        raise ValueError("n_embd must be divisible by n_head")
    return GPTConfig.from_dict(values)
