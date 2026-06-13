# Higher KL, Beta 0.12, K=2

## Purpose

Test whether a stronger KL penalty stabilises the baseline K=2 GRPO run by
anchoring the policy more tightly to the reference model.

## Config

- `ADVANTAGE_ESTIMATOR=grpo`
- `NUM_GENERATIONS=2`
- `NUM_BATCHES=3738`
- `BETA=0.12`
- `EPSILON=0.2`
- `LENGTH_PENALTY_WEIGHT=0.0`

## Result Status

The branch implementation is consolidated as a portable config. No committed
per-prompt evaluation artifact is present in this repository, so this file
records the experiment definition rather than a verified result.

## Reproduce

```bash
cd tpu-2026-main/scripts
./run_experiment.sh ../../experiments/beta_012_k2/config.env
python evaluate.py --preset greedy --source kaggle --ckpt-dir /tmp/content/ckpts_beta_012_k2/actor --out ../../experiments/beta_012_k2/eval_results/beta_012_latest
```
