#!/bin/bash
# Progressive QAT experiment — STE rounding on ALL weights (including banked)
# Run from this directory or from repo root with full path

# --- Smoke test (1xGPU, short run) ---
# SEED=42 RUN_ID=qat_smoke ITERATIONS=500 \
#   torchrun --standalone --nproc_per_node=1 train_gpt.py

# --- Phase 1: Compare QAT strategies ---

# No QAT at all (pure GPTQ post-training)
# SEED=42 RUN_ID=no_qat QAT_ENABLED=0 \
#   torchrun --standalone --nproc_per_node=8 train_gpt.py

# Non-progressive bank QAT (immediate INT6 STE noise)
# SEED=42 RUN_ID=qat_bank QAT_PROGRESSIVE=0 \
#   torchrun --standalone --nproc_per_node=8 train_gpt.py

# Progressive bank QAT (INT8→INT6 over last 30%, default)
# SEED=42 RUN_ID=qat_prog \
#   torchrun --standalone --nproc_per_node=8 train_gpt.py

# Progressive bank QAT, earlier start (last 50%)
# SEED=42 RUN_ID=qat_prog50 LATE_QAT_THRESHOLD=0.50 \
#   torchrun --standalone --nproc_per_node=8 train_gpt.py

# --- Phase 2: Combine with mixed-precision ---

# Progressive QAT + 3 auto INT4 layers
# SEED=42 RUN_ID=qat_mp3 INT4_AUTO_COUNT=3 \
#   torchrun --standalone --nproc_per_node=8 train_gpt.py

# --- Default: print usage ---
echo "Progressive QAT experiment"
echo ""
echo "Usage examples:"
echo "  # Smoke test"
echo "  SEED=42 RUN_ID=qat_smoke ITERATIONS=500 torchrun --standalone --nproc_per_node=1 train_gpt.py"
echo ""
echo "  # Progressive QAT (default, recommended)"
echo "  SEED=42 RUN_ID=qat_prog torchrun --standalone --nproc_per_node=8 train_gpt.py"
echo ""
echo "  # No QAT baseline"
echo "  SEED=42 RUN_ID=no_qat QAT_ENABLED=0 torchrun --standalone --nproc_per_node=8 train_gpt.py"
echo ""
echo "  # Combined with mixed-precision"
echo "  SEED=42 RUN_ID=qat_mp3 INT4_AUTO_COUNT=3 torchrun --standalone --nproc_per_node=8 train_gpt.py"
