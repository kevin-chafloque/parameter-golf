# Architecture

## Directory Layout

```
parameter-golf/
├── train_gpt.py              # Upstream baseline — reference only, do not modify
├── train_gpt_mlx.py          # MLX baseline for local Mac dev — reference only
├── data/                     # Data download pipeline (upstream)
├── records/                  # Official leaderboard submissions (upstream)
│
├── experiments/              # Our experiment workspace
├── scripts/                  # Dev automation & tooling
└── analysis/                 # Result comparison & insights
```

## Upstream vs Ours

Everything at root level (`train_gpt.py`, `train_gpt_mlx.py`, `data/`, `records/`, `requirements.txt`) is **upstream OpenAI code**. We do not modify these files — they're the reference baseline and official leaderboard.

Our work lives in `experiments/`, `scripts/`, and `analysis/`.

## Development Workflow

```
1. Study          Read records/ to understand SOTA techniques
                  ↓
2. Branch         Copy baseline or best experiment → new experiment folder
                  ↓
3. Iterate        Modify train_gpt.py, test locally (MLX) or on 1×GPU
                  ↓
4. Validate       Run 3 seeds on 8×H100, check statistical significance
                  ↓
5. Submit         Copy experiment folder → records/track_10min_16mb/ → PR
```

## The Single-File Constraint

Every experiment's `train_gpt.py` must be **completely self-contained**. The submission artifact is one Python file + its compressed model output. There is no shared library, no imports from other project modules, no config files.

This means:
- Develop new techniques directly in the experiment's train_gpt.py
- Copy-paste between experiments rather than abstracting into shared modules
- Each experiment folder is an island — it can be copied verbatim into records/

## What Matters

The only metric is **val_bpb** (bits-per-byte on FineWeb validation). Lower is better. Current SOTA is ~1.1147. The naive baseline is 1.2244.

Constraints:
- Artifact (code bytes + compressed model) ≤ 16,000,000 bytes
- Training ≤ 10 minutes on 8×H100 SXM
- Evaluation ≤ 10 minutes on 8×H100 SXM
- New record must beat previous by ≥ 0.005 nats at p < 0.01

## Technique Landscape

Leaderboard progression shows these families of improvements compound:

| Category | Techniques seen in records |
|----------|---------------------------|
| Architecture | 11 layers, 3× MLP, BigramHash vocab, U-Net skips, partial RoPE |
| Attention | XSA (cross-shifted attention), GQA tuning, Flash Attention 3 |
| Quantization | INT8 → INT6 → INT5, GPTQ (full Hessian), QAT, mixed precision |
| Compression | zlib → zstd-22 → LZMA level 9 |
| Optimization | Muon momentum tuning, Parallel Muon, EMA/SWA, warmdown scheduling |
| Evaluation | Sliding window eval, test-time training (LoRA TTT) |
| Activation | ReLU² → LeakyReLU(0.5)² |
