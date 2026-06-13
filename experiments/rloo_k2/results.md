# RLOO, K=2

## Purpose

Replace the GRPO group-mean, standardised advantage with Tunix's leave-one-out
advantage estimator while keeping K=2.

## Config

- `ADVANTAGE_ESTIMATOR=rloo`
- `NUM_GENERATIONS=2`
- `NUM_BATCHES=3738`
- `BETA=0.08`
- `EPSILON=0.2`
- `LENGTH_PENALTY_WEIGHT=0.0`

## Result

| Step | Correct | Accuracy | Format accuracy |
| --- | --- | --- | --- |
| 2000 | 0/64 | 0.00% | 0.00% |
| 2500 | 0/64 | 0.00% | 0.00% |
| 3000 | 0/64 | 0.00% | 0.00% |
| 3364 | 0/64 | 0.00% | 0.00% |

## Interpretation

RLOO alone did not fix the K=2 instability. With two completions, the estimator
reduces to a single pairwise reward difference, which is still too noisy for
this reward mixture.

## Reproduce

```bash
cd tpu-2026-main/scripts
./run_experiment.sh ../../experiments/rloo_k2/config.env
python evaluate.py --preset greedy --source kaggle --ckpt-dir /tmp/content/ckpts_rloo_k2/actor --step 3364 --out ../../experiments/rloo_k2/eval_results/rloo_k2_s3364
```
