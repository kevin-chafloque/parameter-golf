#!/bin/bash
# Mixed-precision quantization experiment
# Run from this directory or from repo root with full path

# --- Smoke test (local Mac MLX won't work - this needs CUDA + flash_attn) ---
# For local testing, use a 1xGPU with short run:
# SEED=42 RUN_ID=mp_smoke ITERATIONS=500 INT4_AUTO_COUNT=3 \
#   torchrun --standalone --nproc_per_node=1 train_gpt.py

# --- Full run: auto-assign 3 least-sensitive layers to INT4 ---
# SEED=42 RUN_ID=mp_int4auto3 INT4_AUTO_COUNT=3 \
#   torchrun --standalone --nproc_per_node=8 train_gpt.py

# --- Full run: manual INT4 layers (first 3) ---
# SEED=42 RUN_ID=mp_int4_012 INT4_LAYERS="0,1,2" \
#   torchrun --standalone --nproc_per_node=8 train_gpt.py

# --- Full run: mixed INT4+INT5 ---
# SEED=42 RUN_ID=mp_mixed INT4_LAYERS="0,1" INT5_LAYERS="2,3" \
#   torchrun --standalone --nproc_per_node=8 train_gpt.py

# --- Default: just print usage ---
echo "Usage examples:"
echo "  INT4_AUTO_COUNT=3 torchrun --standalone --nproc_per_node=1 train_gpt.py"
echo "  INT4_LAYERS='0,1,2' torchrun --standalone --nproc_per_node=8 train_gpt.py"
echo "  INT4_LAYERS='0,1' INT5_LAYERS='2,3' torchrun --standalone --nproc_per_node=8 train_gpt.py"
