# scripts/

Automation for the experiment → validate → submit workflow. All scripts should be runnable from the repo root.

## Planned Scripts

- **run.sh** — Launch an experiment with standard env vars. Usage: `./scripts/run.sh experiments/YYYY-MM-DD_name/ [SEED]`
- **run_seeds.sh** — Run an experiment with seeds 42, 314, 999 sequentially. Collects logs.
- **compare.py** — Compare val_bpb across experiments. Read log files, compute means/stds, Welch's t-test for significance.
- **submit.sh** — Package an experiment folder into records/ format with submission.json template.
- **artifact_size.sh** — Quick check: does this experiment fit in 16MB?

## Conventions

- Scripts take the experiment directory as their first argument
- Scripts assume data has been downloaded (`data/datasets/fineweb10B_sp1024/` exists)
- GPU scripts default to `nproc_per_node=1` unless explicitly overridden
- All scripts print to stdout and are pipe-friendly
