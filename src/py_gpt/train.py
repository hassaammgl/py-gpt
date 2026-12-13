"""Training loop for :class:`py_gpt.model.GPT`."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import GPTConfig, TrainConfig, resolve_model_config
from .dataset import BinaryDataset, load_prepared_meta
from .model import GPT
from .tokenizer import Tokenizer, load_tokenizer, save_tokenizer
from .utils import format_count, get_lr, resolve_device, resolve_dtype, set_seed


def evaluate(
    model: nn.Module,
    dataset: BinaryDataset,
    *,
    block_size: int,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    autocast_ctx,
) -> float:
    """Mean cross-entropy loss over a handful of random batches."""
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for _ in range(eval_batches):
            x, y = dataset.get_batch(block_size, batch_size, device)
            with autocast_ctx:
                _, loss, _ = model(x, y)
            losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    best_val_loss: float,
    model_cfg: GPTConfig,
    train_cfg: TrainConfig,
    tokenizer: Tokenizer,
) -> None:
    """Atomically write a self-contained checkpoint (weights + tokenizer + configs)."""
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iter": step,
        "best_val_loss": best_val_loss,
        "model_config": model_cfg.to_dict(),
        "train_config": asdict(train_cfg),
        "tokenizer": tokenizer.to_dict(),
    }
    if scaler.is_enabled():
        payload["scaler"] = scaler.state_dict()

    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def run_training(
    train_cfg: TrainConfig,
    *,
    preset: str = "tiny",
    resume: bool | None = None,
    model_overrides: dict | None = None,
) -> Path:
    """Train a model and return the path of the final checkpoint."""
    if train_cfg.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if train_cfg.batch_size <= 0 or train_cfg.gradient_accumulation_steps <= 0:
        raise ValueError("batch_size and gradient_accumulation_steps must be positive")

    set_seed(train_cfg.seed)
    device = resolve_device(train_cfg.device)
    amp_dtype = resolve_dtype(train_cfg.dtype, device)

    prepared_dir = Path(train_cfg.prepared_dir)
    out_dir = Path(train_cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = load_prepared_meta(prepared_dir)
    tokenizer = load_tokenizer(prepared_dir / "tokenizer.json")
    model_cfg = resolve_model_config(
        preset,
        vocab_size=meta["vocab_size"],
        **(model_overrides or {}),
    )
    block_size = model_cfg.block_size

    np_dtype = np.dtype(meta["dtype"])
    train_data = BinaryDataset(prepared_dir / "train.bin", np_dtype)
    val_data = BinaryDataset(prepared_dir / "val.bin", np_dtype)
    if len(train_data) <= block_size or len(val_data) <= block_size:
        raise ValueError(
            f"dataset too small for block_size={block_size}: "
            f"train={len(train_data)} tokens, val={len(val_data)} tokens. "
            "Add more text or pass a smaller --block-size."
        )

    model: nn.Module = GPT(model_cfg).to(device)
    raw_model = model
    optimizer = raw_model.configure_optimizers(
        train_cfg.weight_decay,
        train_cfg.learning_rate,
        (train_cfg.beta1, train_cfg.beta2),
        device.type,
    )

    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    try:
        scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
    except (AttributeError, TypeError):  # older PyTorch without torch.amp.GradScaler
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    autocast_ctx = torch.autocast(
        device_type=device.type,
        dtype=amp_dtype,
        enabled=amp_dtype != torch.float32,
    )

    latest_path = out_dir / "latest.pt"
    best_path = out_dir / "best.pt"
    start_step = 0
    best_val_loss = float("inf")

    if resume is None:
        resume = True
    if resume and latest_path.exists():
        checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scaler" in checkpoint and scaler.is_enabled():
            scaler.load_state_dict(checkpoint["scaler"])
        start_step = int(checkpoint.get("iter", -1)) + 1
        best_val_loss = float(checkpoint.get("best_val_loss", best_val_loss))
        print(f"resumed from {latest_path} at step {start_step}")

    if train_cfg.compile:
        try:
            model = torch.compile(model)
            print("torch.compile enabled")
        except Exception as exc:  # pragma: no cover - depends on platform
            print(f"torch.compile unavailable, training eagerly ({exc})")

    save_tokenizer(tokenizer, out_dir / "tokenizer.json")
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "preset": preset,
                "model": model_cfg.to_dict(),
                "train": asdict(train_cfg),
                "dataset": meta,
            },
            indent=2,
        )
    )

    tokens_per_step = (
        train_cfg.batch_size
        * train_cfg.gradient_accumulation_steps
        * block_size
    )
    print(f"device: {device} | autocast dtype: {amp_dtype}")
    print(
        f"model: {format_count(raw_model.num_parameters())} parameters | "
        f"block_size: {block_size} | vocab_size: {model_cfg.vocab_size}"
    )
    print(
        f"tokens per step: {tokens_per_step:,} | max steps: {train_cfg.max_steps:,} | "
        f"dataset: {len(train_data):,} train / {len(val_data):,} val tokens"
    )

    model.train()
    t_start = time.time()
    last_log_time = t_start
    last_val_loss = float("inf")

    for step in range(start_step, train_cfg.max_steps):
        lr = get_lr(
            step,
            max_steps=train_cfg.max_steps,
            warmup_steps=train_cfg.warmup_steps,
            learning_rate=train_cfg.learning_rate,
            min_lr_ratio=train_cfg.min_lr_ratio,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(train_cfg.gradient_accumulation_steps):
            x, y = train_data.get_batch(block_size, train_cfg.batch_size, device)
            with autocast_ctx:
                _, loss, _ = model(x, y)
                loss = loss / train_cfg.gradient_accumulation_steps
            scaler.scale(loss).backward()
            loss_accum += loss.item()

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        if train_cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), train_cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if step % train_cfg.log_interval == 0:
            now = time.time()
            elapsed = now - last_log_time
            tokens_per_sec = tokens_per_step / elapsed if elapsed > 0 else 0.0
            print(
                f"step {step:>6}/{train_cfg.max_steps} | loss {loss_accum:.4f} | "
                f"lr {lr:.2e} | {format_count(tokens_per_sec)} tok/s"
            )
            last_log_time = now

        if step % train_cfg.eval_interval == 0 or step == train_cfg.max_steps - 1:
            val_loss = evaluate(
                model,
                val_data,
                block_size=block_size,
                batch_size=train_cfg.batch_size,
                eval_batches=train_cfg.eval_batches,
                device=device,
                autocast_ctx=autocast_ctx,
            )
            last_val_loss = val_loss
            print(f"step {step:>6}/{train_cfg.max_steps} | val loss {val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    best_path,
                    raw_model,
                    optimizer,
                    scaler,
                    step,
                    best_val_loss,
                    model_cfg,
                    train_cfg,
                    tokenizer,
                )

        if step > start_step and step % train_cfg.save_interval == 0:
            save_checkpoint(
                latest_path,
                raw_model,
                optimizer,
                scaler,
                step,
                best_val_loss,
                model_cfg,
                train_cfg,
                tokenizer,
            )

    final_step = max(start_step, train_cfg.max_steps - 1)
    final_val_loss = last_val_loss
    if final_val_loss == float("inf"):
        final_val_loss = evaluate(
            model,
            val_data,
            block_size=block_size,
            batch_size=train_cfg.batch_size,
            eval_batches=train_cfg.eval_batches,
            device=device,
            autocast_ctx=autocast_ctx,
        )
    if final_val_loss < best_val_loss:
        best_val_loss = final_val_loss
        save_checkpoint(
            best_path,
            raw_model,
            optimizer,
            scaler,
            final_step,
            best_val_loss,
            model_cfg,
            train_cfg,
            tokenizer,
        )

    for path, step in ((latest_path, final_step), (out_dir / "final.pt", final_step)):
        save_checkpoint(
            path,
            raw_model,
            optimizer,
            scaler,
            step,
            best_val_loss,
            model_cfg,
            train_cfg,
            tokenizer,
        )

    elapsed = time.time() - t_start
    print(
        f"\ndone in {elapsed / 60:.1f} min | best val loss {best_val_loss:.4f}\n"
        f"checkpoints: {out_dir}/best.pt, {out_dir}/latest.pt, {out_dir}/final.pt"
    )
    return out_dir / "final.pt"
