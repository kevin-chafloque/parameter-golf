# Architecture & Eval Config Sweep

## Hypothesis

The current SOTA (11L/512d, MLP 3x, 8 heads, 4 KV heads) was found empirically but the search space is vast. With 15.9MB/16MB used, small architecture changes that keep artifact size ≤16MB could improve BPB. Additionally, eval-time settings (stride, context length) are undertested.

This is a **pure config sweep** — no code changes from SOTA. All variations use env vars.

## Key Questions

### Architecture Shape
1. Is 11L/512d the Pareto-optimal shape? Or is 10L/576d better (wider, fewer layers)?
2. What about asymmetric designs: fewer KV heads (GQA-style) to free bytes for more layers?
3. Does MLP ratio 3.0x beat 2.5x or 4.0x at the same byte budget?

### Eval-Time Settings
4. Is stride=64 optimal? Stride=32 or stride=16 may score better within eval budget.
5. Does eval_seq_len > train_seq_len improve BPB via NTK-RoPE context extension?
6. What's the effect of different BigramHash dimensions?

## Parameter Budget Estimates

Rough parameter counts (weights only, before quantization):
- 11L/512d, MLP 3x: ~22M params → ~15.9MB compressed INT6
- 10L/576d, MLP 3x: ~25M params → ~17-18MB (too big without mixed-precision!)
- 12L/480d, MLP 3x: ~21M params → ~15.5MB (room for wider bigram?)
- 11L/512d, MLP 2.5x: ~19M params → ~14MB (room for 12th layer!)
- 10L/512d, MLP 3.5x: ~23M params → ~16.5MB (needs INT4 layers to fit)

## Experiment Plan

### Group 1: Architecture Shape (quick — 1 seed each, compare val_bpb)

These test whether alternative shapes beat 11L/512d within the 16MB budget.

### Group 2: Eval-Time Optimization (cheapest — just change eval params)

These use the SOTA-trained model but vary eval-time settings.

### Group 3: Combined (only if Group 1/2 find improvements)

Best architecture + best eval settings, run 3 seeds.

## Important Notes

- Each run is ~10 min on 8xH100. Budget GPU time carefully.
- Architecture runs that exceed 16MB artifact will fail at submission — check `final_int8_zlib_roundtrip` log.
- Eval-only runs (reloading a trained checkpoint) are much faster if supported.
- Some configs may OOM on H100-80GB. If so, reduce batch size.
