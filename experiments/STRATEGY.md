# Competition Strategy

## Decision (2026-04-01)

### Primary: Direction A — Mixed-Precision Quantization + Model Scaling

The artifact is at 15.9/16MB. The binding constraint is bytes. By assigning fewer bits to less-sensitive layers (HAWQ-style Hessian analysis), we free up 1-2MB, enough for 2 more layers or wider MLP.

**Plan:**
1. Implement per-layer sensitivity analysis using Hessian diagonal approximation
2. Assign bit-widths per layer: INT4 for insensitive layers, INT6 for mid, INT8 for critical
3. Replace the uniform INT8 quantization with mixed-precision scheme
4. Use freed bytes to scale model (try 13L/512d or 11L/576d)
5. Retune warmdown/LR for larger model

**Why this wins:**
- The 9→11 layer jump was worth ~0.02 BPB
- Every byte saved = more model capacity = scaling law leverage
- Builds on existing GPTQ infrastructure, not a rewrite
- Low risk: proven concept, incremental on SOTA stack

### Secondary: Direction B — Evaluation-Time Optimization

Layer in after A is stable. Uses separate 10-min eval budget.

- Sliding window eval (stride 16-64)
- Checkpoint ensemble (average 2-3 late checkpoints' predictions)
- Context extension at eval (train 1024, eval 2048+ via RoPE interpolation)

### Parked: Direction C — Sub-4-bit Vector Quantization (QuIP#/AQLM)

Moonshot. Only if A+B have time left. Replace GPTQ with lattice codebook VQ for 3-4 effective bits. Enables 2x model size.

## What NOT to pursue

- TTT: 25 failed attempts on GPTQ stack (PR #756). Dead.
- SmearGate: Failed/neutral on INT6+Parallel Muon stack.
- Binary/Ternary path: Even with 10-100x more params, worse than well-quantized INT6.
- NeoMuon: Incompatible with Parallel Muon stack.
