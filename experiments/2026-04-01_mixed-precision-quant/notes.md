# Mixed-Precision Quantization Experiment

## Hypothesis

The current SOTA uses uniform INT6 (clip_range=31) for all block weights. By assigning INT4 (clip_range=7) to the least Hessian-sensitive layers, we reduce entropy → better LZMA compression → ~1-2MB freed → room for more layers.

## Key Insight

All quantized values are stored as `torch.int8` regardless of effective bit-width. The savings come from **compression**: INT4 values (15 unique values) have ~35% less entropy than INT6 (63 unique values), so LZMA compresses them much better.

## Estimated Savings

- INT6: 63 possible values, ~5.98 bits entropy
- INT4: 15 possible values, ~3.91 bits entropy
- Per MLP layer: fc (512x1536) + proj (1536x512) = 1,572,864 params
- 3 layers at INT4 vs INT6: ~200-400KB compressed savings (estimate)
- That's enough for 1-2 extra transformer layers

## Implementation

1. Compute sensitivity per layer using Hessian trace * weight variance
2. Sort layers, assign INT4 to least sensitive via `INT4_LAYERS` env var or auto
3. GPTQ handles the coarser quantization gracefully (error compensation)
4. Dequantization is unchanged (always `q * scale`)

## Changes from SOTA

- `mixed_quantize_int6`: accepts `layer_clip_ranges` dict for per-layer bit-width
- `compute_layer_sensitivities`: uses collected Hessians to score each layer
- `build_layer_clip_ranges`: auto or manual bit-width assignment
- New env vars: `INT4_LAYERS`, `INT4_AUTO_COUNT`, `INT5_LAYERS`
- Default behavior (no env vars) is identical to SOTA

## Experiment Plan (needs GPU)

### Phase 1: Measure compression savings
```bash
# Baseline: all INT6 (should reproduce SOTA ~1.1147 BPB, ~15.9MB)
SEED=42 RUN_ID=baseline torchrun --standalone --nproc_per_node=8 train_gpt.py

# 3 layers INT4 (auto-selected by sensitivity)
SEED=42 RUN_ID=int4auto3 INT4_AUTO_COUNT=3 torchrun --standalone --nproc_per_node=8 train_gpt.py

# 5 layers INT4
SEED=42 RUN_ID=int4auto5 INT4_AUTO_COUNT=5 torchrun --standalone --nproc_per_node=8 train_gpt.py
```

Compare: artifact size (bytes saved?) and val_bpb (quality loss?).

### Phase 2: Scale model with freed bytes
If 3 INT4 layers save ~500KB, try:
```bash
# 12 layers instead of 11, with 3 INT4 layers
SEED=42 RUN_ID=12L_int4auto3 NUM_LAYERS=12 INT4_AUTO_COUNT=4 \
  torchrun --standalone --nproc_per_node=8 train_gpt.py

# 13 layers, 5 INT4
SEED=42 RUN_ID=13L_int4auto5 NUM_LAYERS=13 INT4_AUTO_COUNT=6 \
  torchrun --standalone --nproc_per_node=8 train_gpt.py
```

### Phase 3: If promising, run 3 seeds (42, 314, 999) for submission
