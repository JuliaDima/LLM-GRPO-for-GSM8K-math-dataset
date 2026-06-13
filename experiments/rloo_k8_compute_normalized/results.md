# RLOO, K=8, Compute Normalized

## Purpose

Test whether the RLOO K=4 improvement scales to a larger comparison group. This
is the cleanest follow-up experiment because it keeps the successful estimator
and increases group size while preserving the approximate rollout budget.

## Config

- `ADVANTAGE_ESTIMATOR=rloo`
- `NUM_GENERATIONS=8`
- `NUM_BATCHES=935`
- `BETA=0.08`
- `EPSILON=0.2`
- `LEARNING_RATE=3e-6`
- `LENGTH_PENALTY_WEIGHT=0.0`

## Result Status

Registered as the next experiment to run. No committed checkpoint evaluation
artifact is present yet, so this file records the experiment definition rather
than a verified result.

## Reproduce

```bash
cd tpu-2026-main/scripts
./run_experiment.sh ../../experiments/rloo_k8_compute_normalized/config.env
python evaluate.py --preset greedy --source kaggle --ckpt-dir /tmp/content/ckpts_rloo_k8_compute_normalized/actor --out ../../experiments/rloo_k8_compute_normalized/eval_results/rloo_k8_latest
```
