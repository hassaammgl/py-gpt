# py-gpt

A complete, from-scratch GPT (decoder-only transformer) in PyTorch. Every
`*.txt` file inside `data/` becomes the training dataset. Tokenization uses the
GPT-2 BPE encoding from [`tiktoken`](https://github.com/openai/tiktoken), so the
vocabulary is the same 50k-token one GPT-2 used.

## What's inside

| File | Purpose |
| --- | --- |
| `src/py_gpt/config.py` | `GPTConfig`, `TrainConfig`, model presets |
| `src/py_gpt/tokenizer.py` | `tiktoken` GPT-2 tokenizer wrapper |
| `src/py_gpt/dataset.py` | scans `data/**/*.txt`, builds `train.bin` / `val.bin`, batching |
| `src/py_gpt/model.py` | GPT-2 style model: causal self-attention, KV cache, sampling |
| `src/py_gpt/train.py` | training loop: AdamW, cosine LR, AMP, grad accumulation, checkpoints |
| `src/py_gpt/generate.py` | checkpoint loading + text generation |
| `src/py_gpt/cli.py` | `prepare` / `train` / `sample` commands |

## Install

```bash
uv sync
```

or with pip:

```bash
pip install -e .
```

Install CUDA torch from the PyTorch index if you want GPU training, e.g.:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
```

`tiktoken` downloads the encoding file on first use (cached afterwards), so the
first `prepare` run needs network access.

## 1. Add your data

```bash
mkdir -p data
# copy any number of .txt files into data/ (sub-folders are scanned too)
```

All `.txt` files are sorted, concatenated with a blank line between them and
split into train/validation tokens (90/10 by default).

## 2. Prepare the dataset

```bash
python -m py_gpt prepare --data-dir data --out-dir data/prepared
```

This tokenizes the corpus with the `gpt2` tiktoken encoding and writes
`data/prepared/{train.bin,val.bin,tokenizer.json,meta.json}`.

Useful flags:

```bash
# a different tiktoken encoding (default is gpt2, 50257 tokens)
python -m py_gpt prepare --encoding cl100k_base

# validation split / corpus truncation
python -m py_gpt prepare --val-fraction 0.05 --max-chars 2000000
```

The chosen encoding and vocabulary size are recorded in `meta.json`, and the
model's vocabulary is taken from there automatically.

## 3. Train

```bash
python -m py_gpt train --preset tiny --max-steps 3000
```

Outputs go to `out/`:

- `best.pt` – best validation loss
- `latest.pt` – most recent periodic checkpoint (resumed automatically)
- `final.pt` – end of training
- `config.json`, `tokenizer.json` – human-readable copies

Each checkpoint stores the weights, optimizer state, model config and tokenizer
encoding, so `sample` only needs the checkpoint file.

Useful flags:

```bash
--preset {tiny,small,medium,gpt2-124m}   # architecture size
--block-size 256 --dropout 0.1           # override the preset
--batch-size 32 --grad-accum 4           # effective batch = 32 * 4
--max-steps 5000 --lr 3e-4 --warmup 200
--device cuda --dtype bfloat16           # or auto / cpu / mps
--compile                                # torch.compile
--no-resume                              # start over, ignore out/latest.pt
```

Presets (vocab size comes from the prepared dataset, e.g. 50257 for `gpt2`):

| preset | layers | heads | width | context |
| --- | --- | --- | --- | --- |
| `tiny` | 4 | 4 | 128 | 128 |
| `small` | 6 | 6 | 384 | 256 |
| `medium` | 8 | 8 | 512 | 512 |
| `gpt2-124m` | 12 | 12 | 768 | 1024 |

## 4. Generate

```bash
python -m py_gpt sample --ckpt out/best.pt \
    --prompt "Once upon a time" \
    --max-new-tokens 300 \
    --temperature 0.8 --top-k 50 --top-p 0.95
```

- `--temperature 0` = greedy decoding
- `--top-k 0` disables top-k filtering
- `--top-p 1.0` disables nucleus filtering

## Notes

- `requires-python >= 3.10`; the layout uses `src/` + `uv_build`.
- Prepared token files are `uint16` (or `uint32` for encodings above 65535 tokens).
- Validation loss is measured on random validation batches with dropout disabled;
  it is a noisy but useful signal.
- On CPU start with `--preset tiny --max-steps 500` to make sure the pipeline
  works, then scale up on GPU.
