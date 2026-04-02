#!/bin/bash
# Architecture & eval config sweep — no code changes, pure env var experiments
# All configs use SOTA train_gpt.py unmodified
#
# Strategy: run Group 1 first (1 seed each), pick winners, then run Group 2,
# finally combine best arch + best eval in Group 3 with 3 seeds.

NPROC=${NPROC:-8}  # 8 for H100 cluster, 1 for single-GPU dev

# =============================================================================
# GROUP 1: Architecture Shape Sweep (1 seed each, ~10 min per run)
# =============================================================================

# --- Baseline: reproduce SOTA ---
# SEED=42 RUN_ID=arch_baseline \
#   torchrun --standalone --nproc_per_node=$NPROC train_gpt.py

# --- Fewer layers, wider model ---
# SEED=42 RUN_ID=arch_10L_544d NUM_LAYERS=10 MODEL_DIM=544 NUM_HEADS=8 NUM_KV_HEADS=4 \
#   torchrun --standalone --nproc_per_node=$NPROC train_gpt.py

# --- More layers, narrower ---
# SEED=42 RUN_ID=arch_12L_480d NUM_LAYERS=12 MODEL_DIM=480 NUM_HEADS=8 NUM_KV_HEADS=4 \
#   torchrun --standalone --nproc_per_node=$NPROC train_gpt.py

# --- Same width, fewer layers, bigger MLP ---
# SEED=42 RUN_ID=arch_10L_mlp35 NUM_LAYERS=10 MLP_MULT=3.5 \
#   torchrun --standalone --nproc_per_node=$NPROC train_gpt.py

# --- Same layers, smaller MLP (frees bytes for wider bigram) ---
# SEED=42 RUN_ID=arch_11L_mlp25 MLP_MULT=2.5 \
#   torchrun --standalone --nproc_per_node=$NPROC train_gpt.py

# --- More layers via smaller MLP ---
# SEED=42 RUN_ID=arch_13L_mlp2 NUM_LAYERS=13 MLP_MULT=2.0 \
#   torchrun --standalone --nproc_per_node=$NPROC train_gpt.py

# --- Aggressive GQA: 2 KV heads instead of 4 ---
# SEED=42 RUN_ID=arch_11L_kv2 NUM_KV_HEADS=2 \
#   torchrun --standalone --nproc_per_node=$NPROC train_gpt.py

# --- Bigger bigram embedding ---
# SEED=42 RUN_ID=arch_bigram4096 BIGRAM_VOCAB_SIZE=4096 BIGRAM_DIM=160 \
#   torchrun --standalone --nproc_per_node=$NPROC train_gpt.py

# =============================================================================
# GROUP 2: Eval-Time Optimization (reuses baseline checkpoint)
# =============================================================================
# These only change eval behavior. If the model supports checkpoint reload,
# you can skip retraining. Otherwise, re-run with different eval env vars.

# --- Stride sweep (default is 64) ---
# SEED=42 RUN_ID=eval_stride32 EVAL_STRIDE=32 \
#   torchrun --standalone --nproc_per_node=$NPROC train_gpt.py

# SEED=42 RUN_ID=eval_stride16 EVAL_STRIDE=16 \
#   torchrun --standalone --nproc_per_node=$NPROC train_gpt.py

# --- Context extension: train 2048, eval 4096 ---
# SEED=42 RUN_ID=eval_ctx4096 EVAL_SEQ_LEN=4096 \
#   torchrun --standalone --nproc_per_node=$NPROC train_gpt.py

# --- Context extension: train 2048, eval 3072 ---
# SEED=42 RUN_ID=eval_ctx3072 EVAL_SEQ_LEN=3072 \
#   torchrun --standalone --nproc_per_node=$NPROC train_gpt.py

# --- Combined: longer context + tighter stride ---
# SEED=42 RUN_ID=eval_ctx4096_s32 EVAL_SEQ_LEN=4096 EVAL_STRIDE=32 \
#   torchrun --standalone --nproc_per_node=$NPROC train_gpt.py

# =============================================================================
# GROUP 3: Best combinations (3 seeds — only after Group 1+2 results)
# =============================================================================

# Example: if 12L/480d + stride=32 + ctx=4096 wins:
# for SEED in 42 314 999; do
#   SEED=$SEED RUN_ID=best_${SEED} NUM_LAYERS=12 MODEL_DIM=480 \
#     EVAL_SEQ_LEN=4096 EVAL_STRIDE=32 \
#     torchrun --standalone --nproc_per_node=$NPROC train_gpt.py
# done

# =============================================================================
echo "Architecture & Eval Config Sweep"
echo ""
echo "Group 1 — Architecture (uncomment one at a time, ~10 min each):"
echo "  arch_baseline, arch_10L_544d, arch_12L_480d, arch_10L_mlp35,"
echo "  arch_11L_mlp25, arch_13L_mlp2, arch_11L_kv2, arch_bigram4096"
echo ""
echo "Group 2 — Eval-time (can reuse trained checkpoint):"
echo "  eval_stride32, eval_stride16, eval_ctx4096, eval_ctx3072, eval_ctx4096_s32"
echo ""
echo "Group 3 — Best combo x3 seeds (after Groups 1+2 complete)"
