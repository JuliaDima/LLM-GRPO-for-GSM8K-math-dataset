# LLM-GRPO-for-GSM8K-math-dataset

GRPO/RLOO finetuning experiments for `google/gemma-3-1b-it` on GSM8K using
Tunix/JAX, LoRA, TensorBoard, and optional W&B logging.

## Why This Layout

The original work lived across several feature branches. This repository now
consolidates those branches into one shared implementation plus a research
registry under `experiments/`.

This is close in spirit to `multi_agents_project_dis-main`: each run has an
explicit `results.md` and exact reproduce config. The difference is that the
LLM repo keeps code shared in `tpu-2026-main/scripts/` instead of copying the
same scripts into every experiment folder. That makes branch unification easier
to maintain while preserving reproducibility.

## Headline Results

Held-out GSM8K evaluation uses 64 prompts with greedy decoding.

| Experiment | Estimator | K | Accuracy | Format | Status |
| --- | --- | ---: | ---: | ---: | --- |
| Base model | none | - | 46.88% | 1.56% | evaluated |
| GRPO baseline | `grpo` | 2 | 0.00% | 7.81% | evaluated |
| RLOO | `rloo` | 2 | 0.00% | 0.00% | evaluated |
| RLOO compute-normalized | `rloo` | 4 | 56.25% | 92.19% | best observed checkpoint |
| RLOO compute-normalized | `rloo` | 8 | pending | pending | next registered run |
| Length penalty | `grpo` | 2 | pending | pending | implemented |
| Higher KL beta=0.12 | `grpo` | 2 | pending | pending | implemented |

The main empirical finding is not "RLOO always wins"; it is that estimator
choice and group size interact. RLOO with K=2 still collapses, while RLOO with
K=4 reaches 56.25% on the held-out subset under a comparable rollout budget.

## Layout

```text
README.md
experiments/
  README.md
  base_model/
  grpo_baseline_k2/
  length_penalty_k2/
  beta_012_k2/
  rloo_k2/
  rloo_k4_compute_normalized/
  rloo_k8_compute_normalized/
report/
  main.tex
  training_curves.png
  reward_breakdown.png
analysis/
  README.md
  fetch_wandb.py
  bootstrap_ci.py
  degenerate_groups.py
tpu-2026-main/
  scripts/
    config.py
    data.py
    rewards.py
    model.py
    train.py
    evaluate.py
    chat.py
    run_tmux.sh
    run_experiment.sh
```

Each experiment folder contains:

- `config.env`: the exact environment overrides for a run.
- `results.md`: hypothesis, config, current results, and reproduce commands.

## Running Experiments

Launch a registered experiment:

```bash
cd tpu-2026-main/scripts
./run_experiment.sh ../../experiments/rloo_k4_compute_normalized/config.env
```

Equivalent direct override style:

```bash
cd tpu-2026-main/scripts
ADVANTAGE_ESTIMATOR=rloo NUM_GENERATIONS=4 NUM_BATCHES=1869 \
  CKPT_DIR=/tmp/content/ckpts_rloo_k4_compute_normalized/ \
  WANDB_NAME=rloo_k4_compute_normalized \
  ./run_tmux.sh
```

Evaluate the base model:

```bash
cd tpu-2026-main/scripts
python evaluate.py --preset greedy --source kaggle --no-restore
```

Evaluate a trained LoRA checkpoint:

```bash
python evaluate.py \
  --preset greedy \
  --source kaggle \
  --ckpt-dir /tmp/content/ckpts_rloo_k4_compute_normalized/actor \
  --step 1682 \
  --out ../../experiments/rloo_k4_compute_normalized/eval_results/rloo_k4_s1682
```

## Consolidated Branches

| Branch | Consolidation outcome |
| --- | --- |
| `origin/rloo-k4-reduced-format-rewards` | Already matched `main`; length penalty kept as configurable reward shaping. |
| `origin/beta_and_length_constraints` | Portable beta/W&B behavior kept; personal checkpoint path removed. |
| `origin/rloo-advantage-estimator` | RLOO estimator, K controls, and results discussion integrated. |
| `origin/Emma_Branch` | Local ignore-file intent kept; `.DS_Store` not merged. |

## Creating Research Artifacts

The multi-agent reference repo is strongest because it commits the evidence
behind the claims. This repo now has the same pipeline:

1. Export W&B time-series CSVs:

```bash
python analysis/fetch_wandb.py --project ENTITY/PROJECT
```

2. Generate evaluation artifacts from checkpoints:

```bash
cd tpu-2026-main/scripts
python evaluate.py \
  --preset greedy \
  --source kaggle \
  --ckpt-dir /tmp/content/ckpts_rloo_k4_compute_normalized/actor \
  --step 1682 \
  --out ../../experiments/rloo_k4_compute_normalized/eval_results/rloo_k4_s1682
```

3. Compute uncertainty from per-prompt CSVs:

```bash
python analysis/bootstrap_ci.py
```

4. Diagnose zero-signal reward groups from W&B CSVs:

```bash
python analysis/degenerate_groups.py
```

See [analysis/README.md](analysis/README.md) for the full workflow.

## Validation

Lightweight checks:

```bash
python3 -m py_compile tpu-2026-main/scripts/config.py tpu-2026-main/scripts/data.py tpu-2026-main/scripts/train.py
python3 -m py_compile tpu-2026-main/scripts/evaluate.py
python3 -m py_compile analysis/fetch_wandb.py analysis/bootstrap_ci.py analysis/degenerate_groups.py
bash -n tpu-2026-main/scripts/run_tmux.sh
bash -n tpu-2026-main/scripts/run_experiment.sh
python3 -m unittest discover -s tests
```
