# Experiment Registry

This directory records hypotheses and exact environment overrides while keeping
shared implementation in `tpu-2026-main/scripts/`. The complete endpoint table
for runs selected into the report is `../analysis/report_run_summary.csv`; the
root README contains the full run ledger and clickable W&B links.

## Decision Structure

| Stage | Runs | Question |
| --- | --- | --- |
| Reproduction | `base_model`, `grpo_baseline_k2` | Does the shipped baseline reproduce, and how does it fail? |
| Direct stabilisation | `length_penalty_k2`, `beta_012_k2` | Can reward shaping or a tighter KL budget rescue K=2? |
| Estimator/group signal | `rloo_k2`, `rloo_k4_compute_normalized`, `rloo_k8_compute_normalized`, GRPO K=4/K=8 queue profiles | Is estimator choice or group size the dominant intervention at equal rollout compute? |
| Local K=8 sweeps | beta 0.04/0.08/0.12 and LR 1e-6/3e-6/5e-6 queue profiles | Which local regularisation setting is strongest after K is selected? |
| Robustness | beta=0.04 seeds 42/1/2/3 | Does the best single run survive training-seed variation? |

## Running and Evaluating

A directory with `config.env` can be launched with:

```bash
cd tpu-2026-main/scripts
./run_experiment.sh ../../experiments/rloo_k4_compute_normalized/config.env
```

The final matrix/sweep profiles are encoded in `run_experiment_queue.sh`:

```bash
./run_experiment_queue.sh compare
./run_experiment_queue.sh grpo-k8-followup
./run_experiment_queue.sh grpo-k8-beta004-seeds
```

Evaluation should always preserve per-prompt evidence:

```bash
NUM_TEST_BATCHES=1319 DATA_SOURCE=kaggle python evaluate.py \
  --preset greedy --source kaggle --ckpt-dir /path/to/actor --step STEP \
  --out ../../experiments/NAME/eval_results/full_test
```

`results.md` files distinguish completed evidence from hypotheses; absence of a
checkpoint or per-prompt artifact must not be represented as a completed run.
