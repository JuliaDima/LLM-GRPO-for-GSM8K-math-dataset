# GRPO Baseline, K=2

## Purpose

Reference LoRA/GRPO run using the original group-normalised advantage estimator
and two completions per prompt.

## Config

- `ADVANTAGE_ESTIMATOR=grpo`
- `NUM_GENERATIONS=2`
- `NUM_BATCHES=3738`
- `BETA=0.08`
- `EPSILON=0.2`
- `LENGTH_PENALTY_WEIGHT=0.0`

## Result

| Metric | Value |
| --- | --- |
| Checkpoint step | 3364 |
| Correct | 0/64 |
| Accuracy | 0.00% |
| Format accuracy | 7.81% |

## Interpretation

This run is the failure case motivating the follow-up experiments. With K=2,
the group-relative signal is based on a single pairwise comparison; the result
collapsed rather than improving on the base model.

## Reproduce

```bash
cd tpu-2026-main/scripts
./run_experiment.sh ../../experiments/grpo_baseline_k2/config.env
python evaluate.py --preset greedy --source kaggle --ckpt-dir /tmp/content/ckpts_grpo_baseline_k2/actor --step 3364 --out ../../experiments/grpo_baseline_k2/eval_results/grpo_baseline_s3364
```
