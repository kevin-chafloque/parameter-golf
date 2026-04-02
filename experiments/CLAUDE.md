# experiments/

Each subfolder is a self-contained experiment. The structure intentionally mirrors `records/track_10min_16mb/` so a winning experiment can be copied directly into a submission PR.

## Creating an Experiment

```bash
# Start from baseline
mkdir -p experiments/YYYY-MM-DD_description
cp train_gpt.py experiments/YYYY-MM-DD_description/

# Or start from best existing experiment
cp -r experiments/best_so_far/ experiments/YYYY-MM-DD_new_idea/
```

Name format: `YYYY-MM-DD_short-description` (e.g., `2026-04-01_xsa-all-layers`).

## Experiment Folder Contents

```
experiments/YYYY-MM-DD_description/
├── train_gpt.py         # REQUIRED — self-contained training script
├── requirements.txt     # Only if extra deps beyond root requirements.txt
├── run.sh               # Launch command with env vars for this experiment
├── notes.md             # Hypothesis, changes made, results, conclusions
└── logs/                # Training output (git-ignored)
    ├── seed_42.log
    ├── seed_314.log
    └── seed_999.log
```

Only `train_gpt.py` is strictly required. Everything else is for our own tracking.

## Rules

- **train_gpt.py must be self-contained.** No imports from other project directories. Every function, class, and constant lives in the file.
- **Do not share code between experiments via imports.** Copy-paste is correct here — it preserves the single-file submission model.
- **Run 3 seeds** (42, 314, 999) before declaring a result. Report the mean val_bpb.
- **Track artifact size.** The `final_int8_zlib_roundtrip` log line tells you compressed size. Must be under 16,000,000 bytes total (code + model).

## Promoting to Submission

When an experiment beats SOTA by ≥ 0.005 nats at p < 0.01:

1. Copy folder to `records/track_10min_16mb/YYYY-MM-DD_Name/`
2. Add `submission.json` (see existing records for schema)
3. Add `README.md` explaining the approach
4. Include seed log files
5. Open PR against upstream
