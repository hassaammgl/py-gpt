"""Load a checkpoint and sample text from the model."""

from __future__ import annotations

import time
from pathlib import Path

import torch

from .config import GPTConfig
from .model import GPT
from .tokenizer import Tokenizer, tokenizer_from_dict
from .utils import resolve_device, set_seed


def load_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "auto",
) -> tuple[GPT, Tokenizer, dict]:
    """Rebuild the model + tokenizer stored inside a checkpoint."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")

    device = resolve_device(device) if isinstance(device, str) else device
    payload = torch.load(path, map_location=device, weights_only=False)

    model_cfg = GPTConfig.from_dict(payload["model_config"])
    model = GPT(model_cfg).to(device)
    model.load_state_dict(payload["model"])
    model.eval()

    tokenizer = tokenizer_from_dict(payload["tokenizer"])
    return model, tokenizer, payload


def generate_text(
    model: GPT,
    tokenizer: Tokenizer,
    prompt: str = "",
    *,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int | None = None,
    device: torch.device | str = "auto",
    stream: bool = True,
) -> str:
    """Sample a continuation for ``prompt`` and return the full text."""
    if seed is not None:
        set_seed(seed)

    device = resolve_device(device) if isinstance(device, str) else device
    ids = tokenizer.encode(prompt)
    if not ids:
        # The model needs at least one token to condition on.
        ids = [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    start = time.time()
    out = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        use_cache=True,
    )
    elapsed = time.time() - start

    text = tokenizer.decode(out[0].tolist())
    if stream:
        print(text)
        tokens_per_sec = max_new_tokens / elapsed if elapsed > 0 else 0.0
        print(f"\n[{max_new_tokens} tokens in {elapsed:.2f}s, {tokens_per_sec:.1f} tok/s]")
    return text
