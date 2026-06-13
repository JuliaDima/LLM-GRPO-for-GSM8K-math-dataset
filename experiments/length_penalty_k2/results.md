# Length Penalty, K=2

## Purpose

Test whether a capped anti-rambling reward reduces the response-length and
format-hacking failure mode without changing the GRPO estimator.

## Config

- `ADVANTAGE_ESTIMATOR=grpo`
- `NUM_GENERATIONS=2`
- `NUM_BATCHES=3738`
- `BETA=0.08`
- `LENGTH_PENALTY_WEIGHT=0.15`
- `LENGTH_PENALTY_TARGET_WORDS=220`
- `LENGTH_PENALTY_MAX=2.0`

## Result Status

Implemented in shared code and registered here, but no committed per-prompt
evaluation artifact is present in this repository. Treat this as a runnable
experiment definition, not a completed result claim.

## Reproduce

```bash
cd tpu-2026-main/scripts
./run_experiment.sh ../../experiments/length_penalty_k2/config.env
python evaluate.py --preset greedy --source kaggle --ckpt-dir /tmp/content/ckpts_length_penalty_k2/actor --out ../../experiments/length_penalty_k2/eval_results/length_penalty_latest
```
