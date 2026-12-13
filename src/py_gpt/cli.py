"""Command line interface: prepare -> train -> sample."""

from __future__ import annotations

import argparse

from .config import MODEL_PRESETS, TrainConfig
from .dataset import prepare_dataset
from .generate import generate_text, load_checkpoint
from .tokenizer import DEFAULT_ENCODING
from .train import run_training


def _add_common_device_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="compute device (default: auto-detect)",
    )


def cmd_prepare(args: argparse.Namespace) -> None:
    prepare_dataset(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        encoding=args.encoding,
        val_fraction=args.val_fraction,
        max_chars=args.max_chars,
        chunk_chars=args.chunk_chars,
    )


def cmd_train(args: argparse.Namespace) -> None:
    train_cfg = TrainConfig(
        prepared_dir=args.prepared_dir,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        warmup_steps=args.warmup,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        device=args.device,
        dtype=args.dtype,
        compile=args.compile,
        seed=args.seed,
    )
    overrides = {}
    if args.block_size is not None:
        overrides["block_size"] = args.block_size
    if args.dropout is not None:
        overrides["dropout"] = args.dropout

    run_training(
        train_cfg,
        preset=args.preset,
        resume=not args.no_resume,
        model_overrides=overrides,
    )


def cmd_sample(args: argparse.Namespace) -> None:
    model, tokenizer, _ = load_checkpoint(args.ckpt, args.device)
    generate_text(
        model,
        tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        top_p=args.top_p,
        seed=args.seed,
        device=args.device,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="py-gpt",
        description="Train a GPT from scratch on every .txt file in a folder.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare",
        help="tokenize data/*.txt into train.bin / val.bin",
    )
    prepare.add_argument("--data-dir", default="data", help="folder scanned for .txt files")
    prepare.add_argument("--out-dir", default="data/prepared", help="where prepared files are written")
    prepare.add_argument(
        "--encoding",
        default=DEFAULT_ENCODING,
        help="tiktoken encoding: cl100k_base (GPT-4, default), gpt2, p50k_base, o200k_base, ...",
    )
    prepare.add_argument("--val-fraction", type=float, default=0.1, help="fraction of tokens used for validation")
    prepare.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="optionally truncate the corpus to this many characters",
    )
    prepare.add_argument(
        "--chunk-chars",
        type=int,
        default=5_000_000,
        help="tokenize the corpus in chunks of this size (0 = all at once)",
    )
    prepare.set_defaults(func=cmd_prepare)

    train = subparsers.add_parser("train", help="train the model")
    train.add_argument("--preset", default="tiny", choices=sorted(MODEL_PRESETS))
    train.add_argument("--prepared-dir", default="data/prepared")
    train.add_argument("--out-dir", default="out")
    train.add_argument("--block-size", type=int, default=None, help="override the preset context length")
    train.add_argument("--dropout", type=float, default=None, help="override the preset dropout")
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--grad-accum", type=int, default=1, help="gradient accumulation steps")
    train.add_argument("--max-steps", type=int, default=3000)
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--weight-decay", type=float, default=0.1)
    train.add_argument("--grad-clip", type=float, default=1.0)
    train.add_argument("--warmup", type=int, default=100)
    train.add_argument("--eval-interval", type=int, default=250)
    train.add_argument("--eval-batches", type=int, default=50)
    train.add_argument("--log-interval", type=int, default=10)
    train.add_argument("--save-interval", type=int, default=1000)
    train.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    train.add_argument("--compile", action="store_true", help="enable torch.compile")
    train.add_argument("--seed", type=int, default=1337)
    train.add_argument(
        "--no-resume",
        action="store_true",
        help="ignore out/latest.pt and start from scratch",
    )
    _add_common_device_args(train)
    train.set_defaults(func=cmd_train)

    sample = subparsers.add_parser("sample", help="generate text from a checkpoint")
    sample.add_argument("--ckpt", default="out/best.pt", help="checkpoint path")
    sample.add_argument("--prompt", default="", help="text to continue")
    sample.add_argument("--max-new-tokens", type=int, default=200)
    sample.add_argument("--temperature", type=float, default=0.8, help="0 = greedy decoding")
    sample.add_argument("--top-k", type=int, default=0, help="0 disables top-k filtering")
    sample.add_argument("--top-p", type=float, default=1.0, help="1.0 disables nucleus filtering")
    sample.add_argument("--seed", type=int, default=None)
    _add_common_device_args(sample)
    sample.set_defaults(func=cmd_sample)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")
    return 0
