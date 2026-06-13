# RLOO, K=8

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

| Checkpoint | Correct | Accuracy | Partial | Format | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| 2000 | 18/64 | 28.12% | 29.69% | 35.94% | Final result for the 2000 checkpoint |
| 448 | 29/64 | 45.31% | 46.88% | 92.19% | Best checkpoint |
| Final checkpoint | 2/64 | 3.12% | 6.25% | 12.50% | Final checkpoint result |

## Reproduce

```bash
cd tpu-2026-main/scripts
./run_experiment.sh ../../experiments/rloo_k8_compute_normalized/config.env
python evaluate.py --preset greedy --source kaggle --ckpt-dir /tmp/content/ckpts_rloo_k8_compute_normalized/actor --out ../../experiments/rloo_k8_compute_normalized/eval_results/rloo_k8_latest
```
