# Analysis Artifact Workflow

This folder turns completed runs into the evidence layer expected from a
research-grade repo:

- W&B CSVs for reward/KL/length/degenerate-group time series
- `eval_results/` JSON + per-prompt CSV artifacts from checkpoint evaluation
- bootstrap confidence intervals over held-out prompt correctness
- degenerate-group analysis from W&B reward min/max logs
- Markdown tables that can be copied into the root README or report

## 1. Export W&B CSVs

Run this wherever `wandb` is installed and authenticated. It does not use TPU
compute.

```bash
python analysis/fetch_wandb.py \
  --project ENTITY/PROJECT
```

By default, it reads each `experiments/*/config.env`, uses `WANDB_NAME` as the
W&B display name, and writes CSVs under `analysis/wandb_csvs/`.

If W&B display names differ from the local experiment names, pass explicit run
mappings:

```bash
python analysis/fetch_wandb.py \
  --project ENTITY/PROJECT \
  --run rloo_k4_compute_normalized=actual_wandb_display_name
```

## 2. Create `eval_results/`

Each trained checkpoint should be evaluated with `--out`, which writes:

- `<prefix>_summary.json`
- `<prefix>_per_prompt.csv`

Example:

```bash
cd tpu-2026-main/scripts
python evaluate.py \
  --preset greedy \
  --source kaggle \
  --ckpt-dir /tmp/content/ckpts_rloo_k4_compute_normalized/actor \
  --step 1682 \
  --out ../../experiments/rloo_k4_compute_normalized/eval_results/rloo_k4_s1682
```

For the base model:

```bash
python evaluate.py \
  --preset greedy \
  --source kaggle \
  --no-restore \
  --out ../../experiments/base_model/eval_results/base
```

## 3. Bootstrap Accuracy CIs

Once `experiments/*/eval_results/*_per_prompt.csv` exists:

```bash
python analysis/bootstrap_ci.py
```

This writes `analysis/accuracy_ci.md`.

## 4. Degenerate-Group Analysis

After W&B CSVs are exported:

```bash
python analysis/degenerate_groups.py
```

This writes:

- `analysis/degenerate_groups.csv`
- `analysis/degenerate_groups_binned.csv`

## 5. Strong Top-Level Narrative

The root README should be updated only from verified artifacts:

1. Use `experiments/*/results.md` for hypotheses and config provenance.
2. Use `experiments/*/eval_results/*_summary.json` for headline metrics.
3. Use `analysis/accuracy_ci.md` for uncertainty.
4. Use `analysis/degenerate_groups.csv` for failure-mode diagnosis.
5. Link or cite W&B CSVs from `analysis/wandb_csvs/` for training curves.

This keeps the repo honest: implemented variants can be listed as pending, but
accuracy claims should come from committed eval artifacts.
