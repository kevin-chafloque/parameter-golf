# Progressive Quantization-Aware Training (QAT)

## Hypothesis

The current SOTA applies QAT only to `CastedLinear` layers (bigram_proj, etc.) — the main block weights stored in banked tensors (qo_bank, kv_bank, mlp_up_bank, mlp_down_bank) are never QAT'd. This means ~99% of model parameters train with full precision but are then quantized to INT6 post-training via GPTQ.

By applying STE-based QAT to **all** weights (including banked), the model learns to be robust to quantization noise during training. Progressive scheduling (INT8→INT6 over warmdown) avoids destroying early training dynamics.

## Key Insight

The GPTQ error compensation is good but not perfect — it introduces ~0.01-0.02 BPB degradation vs the unquantized model. If the model trains with quantization noise from the start (or at least during warmdown), the weights naturally settle in quantization-friendly basins, reducing the gap.

## What's Different from SOTA QAT

SOTA has `QAT_ENABLED` but it only affects `CastedLinear.forward()`. The banked weights are accessed via `self.qo_bank[i]` directly in `GPT.forward()` — these bypass CastedLinear entirely.

**Our fix**: `GPT._qat_bank_w()` wraps every bank weight access with STE rounding, so all 6 bank weight types (qo, kv, mlp_up, mlp_down for encoder + decoder patterns) get QAT treatment.

## Progressive Schedule

Instead of immediate INT6 STE noise (which destabilizes early training):

```
progress = min(1.0, 1.0 - scale / late_qat_threshold)
effective_clip_range = 127 - progress * (127 - target_clip_range)
```

- At scale=1.0 (start): progress=0, clip_range=127 (INT8, almost no noise)
- At scale=late_qat_threshold: progress=0, QAT begins
- Over warmdown: progress→1.0, clip_range→target (31 for INT6, 7 for INT4)

Default `LATE_QAT_THRESHOLD=0.30` means QAT engages in the last 30% of training.

## Stacks With Mixed-Precision

This experiment also supports INT4_LAYERS/INT5_LAYERS env vars. If combined with mixed-precision:
- Sensitive layers get INT6 QAT (clip_range 31)
- Insensitive layers get INT4 QAT (clip_range 7)
- Each layer learns robustness to its *actual* target bit-width

## Experiment Plan

### Phase 1: Measure QAT impact on quantization quality
```bash
# Baseline: SOTA (QAT on CastedLinear only, no bank QAT)
SEED=42 RUN_ID=baseline QAT_ENABLED=0 torchrun --standalone --nproc_per_node=8 train_gpt.py

# Bank QAT, non-progressive (immediate INT6 STE)
SEED=42 RUN_ID=qat_bank QAT_PROGRESSIVE=0 torchrun --standalone --nproc_per_node=8 train_gpt.py

# Bank QAT, progressive (INT8→INT6 over last 30%)
SEED=42 RUN_ID=qat_prog torchrun --standalone --nproc_per_node=8 train_gpt.py

# Bank QAT, progressive, earlier start (last 50%)
SEED=42 RUN_ID=qat_prog50 LATE_QAT_THRESHOLD=0.50 torchrun --standalone --nproc_per_node=8 train_gpt.py
```

Compare: val_bpb (does QAT reduce quant degradation?), training stability (loss curves).

### Phase 2: Combine with mixed-precision
```bash
# Progressive QAT + 3 INT4 layers
SEED=42 RUN_ID=qat_mp3 INT4_AUTO_COUNT=3 torchrun --standalone --nproc_per_node=8 train_gpt.py

# Progressive QAT + 5 INT4 layers
SEED=42 RUN_ID=qat_mp5 INT4_AUTO_COUNT=5 torchrun --standalone --nproc_per_node=8 train_gpt.py
```

### Phase 3: If promising, run 3 seeds (42, 314, 999) for submission
