# RLOO, K=4, Compute Normalized

## Purpose

Test whether RLOO becomes useful when each prompt has a larger comparison group.
The run uses K=4 and halves `NUM_BATCHES` so total sampled completions are
comparable to the K=2 baseline.

## Config

- `ADVANTAGE_ESTIMATOR=rloo`
- `NUM_GENERATIONS=4`
- `NUM_BATCHES=1869`
- `BETA=0.08`
- `EPSILON=0.2`
- `LENGTH_PENALTY_WEIGHT=0.0`

## Result

| Step | Correct | Accuracy | Format accuracy |
| --- | --- | --- | --- |
| 500 | 35/64 | 54.69% | 89.06% |
| 1000 | 36/64 | 56.25% | 89.06% |
| 1500 | 36/64 | 56.25% | 92.19% |
| 1682 | 35/64 | 54.69% | 89.06% |

## Interpretation

This is the strongest completed variant in the consolidated repository. The
larger group size stabilises RLOO and improves over the base model under the
same held-out GSM8K evaluation protocol.

## Reproduce

```bash
cd tpu-2026-main/scripts
./run_experiment.sh ../../experiments/rloo_k4_compute_normalized/config.env
python evaluate.py --preset greedy --source kaggle --ckpt-dir /tmp/content/ckpts_rloo_k4_compute_normalized/actor --step 1682 --out ../../experiments/rloo_k4_compute_normalized/eval_results/rloo_k4_s1682
```
