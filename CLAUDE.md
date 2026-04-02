# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Parameter Golf** is an OpenAI-sponsored ML competition (March 18 – April 30, 2026) to train the best language model that fits in a **16MB artifact** (code + compressed model) and trains in **under 10 minutes on 8×H100 GPUs**. Scoring metric is **bits-per-byte (BPB)** on a FineWeb validation set, calculated tokenizer-agnostically. Current SOTA: ~1.1147 BPB. Naive baseline: 1.2244 BPB.

Adapted from [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) (MIT, Keller Jordan).

## Repository Structure

```
train_gpt.py / train_gpt_mlx.py    Upstream baselines — reference only, do not modify
data/                               Data download pipeline (upstream)
records/                            Official leaderboard submissions (upstream)

experiments/                        Our experiment workspace (self-contained folders)
scripts/                            Dev automation (launchers, comparisons, packaging)
analysis/                           Result analysis & insights
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for workflow, constraints, and technique landscape.

**Upstream** (`train_gpt.py`, `data/`, `records/`) is OpenAI's — we don't touch it.
**Ours** (`experiments/`, `scripts/`, `analysis/`) is where all development happens.

## The Single-File Rule

Every experiment's `train_gpt.py` is **completely self-contained**. No shared libraries, no imports from other project modules, no config files. Copy-paste between experiments is correct — it preserves the submission model.

## Commands

### Setup (Mac/Apple Silicon local dev)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install mlx numpy sentencepiece huggingface-hub datasets tqdm
```

### Setup (Remote GPU / CUDA)
```bash
pip install -r requirements.txt
```

### Download Data
```bash
# Full dataset (80 shards = 8B tokens + validation)
python3 data/cached_challenge_fineweb.py --variant sp1024

# Small subset for local iteration
python3 data/cached_challenge_fineweb.py --variant sp1024 --train-shards 1
```

### Train (MLX — local Mac)
```bash
RUN_ID=mlx_smoke ITERATIONS=200 TRAIN_BATCH_TOKENS=8192 VAL_LOSS_EVERY=0 VAL_BATCH_SIZE=8192 python3 train_gpt_mlx.py
```

### Train (CUDA — single GPU)
```bash
RUN_ID=baseline torchrun --standalone --nproc_per_node=1 train_gpt.py
```

### Train (CUDA — 8×H100, leaderboard)
```bash
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

### Train an Experiment
```bash
cd experiments/YYYY-MM-DD_name/
SEED=42 RUN_ID=seed42 torchrun --standalone --nproc_per_node=1 train_gpt.py
```

All hyperparameters are **environment variables**. See the `Hyperparameters` class at the top of any `train_gpt.py`.

There is no test suite, linter, or CI/CD. The "test" is the val_bpb score.

## Key Components in train_gpt.py

1. **Hyperparameters** — All config via `os.environ.get()`. Defaults: 9 layers, 512 dim, 1024 vocab, tied embeddings.
2. **Model (GPT)** — Transformer with RMSNorm, GQA (8q/4kv heads), RoPE, U-Net skip connections, ReLU² MLP. Weights FP32, compute BF16 (`CastedLinear`).
3. **Muon Optimizer** — Newton-Schulz orthogonalized updates for matrix params. Adam for embeddings + scalars. Separate LR groups.
4. **Quantization** — Post-training INT8: per-row for matrices, per-tensor for vectors. Small tensors (<65K) kept FP16. Control tensors kept FP32. Compressed zlib level 9. Roundtrip validated.
5. **Evaluation** — Tokenizer-agnostic BPB via SentencePiece boundary detection. Not plain cross-entropy.
6. **Data Loading** — Binary shards (256-int header + uint16 tokens). `DistributedTokenLoader` for multi-GPU.

## Submission Rules

- Artifact ≤ 16,000,000 bytes (decimal, not MiB) = code bytes + compressed model
- Training ≤ 10 min, evaluation ≤ 10 min on 8×H100 SXM
- New record: beat previous by ≥ 0.005 nats at p < 0.01 (3+ seeds: 42, 314, 999)
- No network calls or training data during evaluation
- Cannot train on validation data; TTT only on already-evaluated tokens
- External packages allowed (include `requirements.txt`)

## Key Metrics in Logs

```
final_int8_zlib_roundtrip val_loss:X.XXXX val_bpb:Y.YYYY    ← the score that matters
Total submission size int8+zlib: ZZZZ bytes                   ← must be < 16,000,000
```
