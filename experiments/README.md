# Experiment Registry

This directory is the consolidated research log for the GRPO experiments in this
repository. It mirrors the structure used by `multi_agents_project_dis-main`,
but keeps the executable code shared in `tpu-2026-main/scripts/` so fixes are
made once and experiment definitions stay small.

Each experiment directory contains:

- `config.env`: exact environment overrides for `tpu-2026-main/scripts/run_experiment.sh`
- `results.md`: hypothesis, key config, current evaluation status, and reproduce commands

Run an experiment from the TPU project scripts directory:

```bash
cd tpu-2026-main/scripts
./run_experiment.sh ../../experiments/rloo_k4_compute_normalized/config.env
```

Evaluate checkpoints with `evaluate.py`:

```bash
python evaluate.py --preset greedy --ckpt-dir /path/to/ckpts/actor --step 1682 --out eval_results/run_name
python evaluate.py --preset greedy --no-restore --out eval_results/base
```

## Runs

| Experiment | Source branch | Status | Main change |
| --- | --- | --- | --- |
| `base_model` | `main` | Evaluated | Frozen Gemma-3 baseline |
| `grpo_baseline_k2` | `main` | Evaluated | Original GRPO, K=2 |
| `length_penalty_k2` | `rloo-k4-reduced-format-rewards` / `main` | Implemented, pending artifact | Optional capped length penalty |
| `beta_012_k2` | `beta_and_length_constraints` | Implemented, pending artifact | Higher KL coefficient |
| `rloo_k2` | `rloo-advantage-estimator` | Evaluated | RLOO advantage estimator, K=2 |
| `rloo_k4_compute_normalized` | `rloo-advantage-estimator` | Evaluated | RLOO with K=4 and fewer batches |
| `rloo_k8_compute_normalized` | new registered experiment | Pending run | RLOO with K=8 and quarter batches |

## Branch Consolidation Notes

- `origin/rloo-k4-reduced-format-rewards` already pointed at `main`; its
  controlled length-penalty implementation is preserved through configurable
  reward settings.
- `origin/beta_and_length_constraints` contained useful W&B metric plumbing and
  a beta experiment, but also hardcoded a personal checkpoint path. The portable
  behavior is represented here through `BETA=0.12` and env-driven checkpoint
  settings.
- `origin/rloo-advantage-estimator` is represented by `ADVANTAGE_ESTIMATOR=rloo`
  and the RLOO result summaries.
- `origin/Emma_Branch` only added local ignore-file changes and `.DS_Store`; no
  model or experiment code was merged from that branch.

check editing - emma