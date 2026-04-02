#!/bin/bash
# Master experiment runner for H200 GPU session
# Prioritized order: highest-impact experiments first
#
# Usage:
#   chmod +x run_all.sh
#   ./run_all.sh          # prints plan
#   ./run_all.sh go       # runs the priority queue
#
# Each run takes ~10 min on 8xH100 (slightly faster on 1xH200).
# Total: ~8 runs = ~80 min for Phase 1 across all experiments.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
NPROC=${NPROC:-1}  # Set to 8 for multi-GPU

log() { echo "[$(date +%H:%M:%S)] $*"; }

run_experiment() {
    local dir="$1" desc="$2"
    shift 2
    log "=== START: $desc ==="
    log "Dir: $dir"
    log "Env: $*"
    cd "$SCRIPT_DIR/$dir"
    env "$@" torchrun --standalone --nproc_per_node=$NPROC train_gpt.py 2>&1 | tee "logs/${desc}.log"
    log "=== DONE: $desc ==="
    echo ""
}

if [ "${1:-}" != "go" ]; then
    echo "Experiment Priority Queue (Phase 1 — 1 seed each)"
    echo "=================================================="
    echo ""
    echo "Priority 1 — Baselines & quick wins:"
    echo "  1. SOTA baseline reproduce           (arch-eval-sweep, ~10 min)"
    echo "  2. Progressive QAT                    (progressive-qat, ~10 min)"
    echo "  3. Mixed-precision 3 INT4 layers      (mixed-precision-quant, ~10 min)"
    echo ""
    echo "Priority 2 — Architecture exploration:"
    echo "  4. 12L/480d (more depth, less width)  (arch-eval-sweep, ~10 min)"
    echo "  5. 13L + MLP 2.0x (max depth)         (arch-eval-sweep, ~10 min)"
    echo "  6. 11L + 2 KV heads (GQA savings)     (arch-eval-sweep, ~10 min)"
    echo ""
    echo "Priority 3 — Eval-time (cheapest):"
    echo "  7. Stride=32 eval                     (arch-eval-sweep, ~10 min)"
    echo "  8. Context extension eval_seq=4096    (arch-eval-sweep, ~10 min)"
    echo ""
    echo "Total Phase 1: ~80 min on 1xH200"
    echo ""
    echo "Run with: NPROC=1 ./run_all.sh go"
    exit 0
fi

# Create log dirs
mkdir -p "$SCRIPT_DIR/2026-04-01_arch-eval-sweep/logs"
mkdir -p "$SCRIPT_DIR/2026-04-01_progressive-qat/logs"
mkdir -p "$SCRIPT_DIR/2026-04-01_mixed-precision-quant/logs"

log "Starting Phase 1 experiment queue (NPROC=$NPROC)"

# --- Priority 1: Baselines & quick wins ---

run_experiment "2026-04-01_arch-eval-sweep" "p1_baseline" \
    SEED=42 RUN_ID=baseline

run_experiment "2026-04-01_progressive-qat" "p1_qat_progressive" \
    SEED=42 RUN_ID=qat_prog

run_experiment "2026-04-01_mixed-precision-quant" "p1_int4auto3" \
    SEED=42 RUN_ID=int4auto3 INT4_AUTO_COUNT=3

# --- Priority 2: Architecture ---

run_experiment "2026-04-01_arch-eval-sweep" "p2_12L_480d" \
    SEED=42 RUN_ID=arch_12L_480d NUM_LAYERS=12 MODEL_DIM=480 NUM_HEADS=8 NUM_KV_HEADS=4

run_experiment "2026-04-01_arch-eval-sweep" "p2_13L_mlp2" \
    SEED=42 RUN_ID=arch_13L_mlp2 NUM_LAYERS=13 MLP_MULT=2.0

run_experiment "2026-04-01_arch-eval-sweep" "p2_11L_kv2" \
    SEED=42 RUN_ID=arch_11L_kv2 NUM_KV_HEADS=2

# --- Priority 3: Eval-time ---

run_experiment "2026-04-01_arch-eval-sweep" "p3_stride32" \
    SEED=42 RUN_ID=eval_stride32 EVAL_STRIDE=32

run_experiment "2026-04-01_arch-eval-sweep" "p3_ctx4096" \
    SEED=42 RUN_ID=eval_ctx4096 EVAL_SEQ_LEN=4096

log "Phase 1 complete! Review logs to pick winners for Phase 2 (3-seed runs)."
