# analysis/

Tools for understanding experiment results and guiding next steps.

## Scope

- Compare val_bpb across experiments (tables, trends)
- Statistical significance testing (Welch's t-test, p-values)
- Artifact size budget analysis (what's eating bytes)
- Technique attribution (which changes drove which improvements)

## Conventions

- Read log files from `experiments/*/logs/` and `records/track_10min_16mb/`
- The key lines in logs are `final_int8_zlib_roundtrip val_loss:X val_bpb:Y` and `Total submission size int8+zlib: Z bytes`
- New records require: improvement ≥ 0.005 nats, p < 0.01, 3+ seeds
