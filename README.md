# LLM-GRPO-for-GSM8K-math-dataset

GRPO/RLOO finetuning experiments for `google/gemma-3-1b-it` on GSM8K using
Tunix/JAX, LoRA, TensorBoard, full-test greedy evaluation, and optional W&B
logging.

## Artifacts and Source Notes

The long-form experiment notes are in `/home/ext_iuliaelisa15_gmail_com/experiment_log.md`.
That file is the source for the historical W&B ledger below.

Saved checkpoints/models that were moved to [this Drive link](https://drive.google.com/drive/folders/13yJ-zTM099fuvW5ZOWcdRaDaEg3Sjt_M).

## Why This Layout

The original work lived across several feature branches. This branch keeps one
shared implementation in `tpu-2026-main/scripts/` and records the queue-run
experiments in the scripts README instead of copying code into every experiment
folder.

A separate registry-style layout exists on `origin/feat/unify-experiments` with
`experiments/`, `analysis/`, and `tests/`. That branch is useful as a template
for research artifacts, but this queue branch currently keeps the reproducible
run definitions in:

```text
tpu-2026-main/scripts/run_experiment_queue.sh
tpu-2026-main/scripts/eval_grpo_k8_sweeps.sh
tpu-2026-main/scripts/eval_grpo_k8_beta004_seeds.sh
tpu-2026-main/scripts/README.md
```

The detailed queue record, configs, checkpoint steps, and eval tables are in
[tpu-2026-main/scripts/README.md](tpu-2026-main/scripts/README.md), section 6.

## Headline Results

All results below are greedy full-test GSM8K evaluations with
`NUM_TEST_BATCHES=1319`.

| Rank | Experiment | Estimator | K | Beta | LR | Seed | Correct | Acc | Partial | Format | Status |
|---:|------------|-----------|---:|---:|---:|---:|---:|---:|---:|---:|--------|
| 1 | `grpo-k8-beta-004` | `grpo` | 8 | 0.04 | `3e-6` | 42 | `759/1319` | `57.54%` | `59.36%` | `91.89%` | best single run |
| 2 | `grpo-k8` | `grpo` | 8 | 0.08 | `3e-6` | 42 | `745/1319` | `56.48%` | `58.61%` | `88.93%` | matrix winner before beta sweep |
| 3 | `rloo-k8-normalized` | `rloo` | 8 | 0.08 | `3e-6` | 42 | `735/1319` | `55.72%` | `58.15%` | `88.17%` | strong normalized RLOO result |
| 4 | `rloo-k4-beta-005-existing` | `rloo` | 4 | 0.05 | `3e-6` | 42 | `698/1319` | `52.92%` | `55.95%` | `90.14%` | previous best full-test run |
| 5 | `grpo-k4` | `grpo` | 4 | 0.08 | `3e-6` | 42 | `651/1319` | `49.36%` | `52.24%` | `89.16%` | normalized GRPO K=4 control |

Reference full-test evaluations:

| Model/checkpoint | Correct | Acc | Partial | Format | Notes |
|------------------|---:|---:|---:|---:|-------|
| Base `google/gemma-3-1b-it` | `622/1319` | `47.16%` | `49.43%` | `4.55%` | `evaluate.py --no-restore` |
| Baseline/default GRPO, step 3364 | `82/1319` | `6.22%` | `6.37%` | `11.75%` | Restored from `logs/ckpts_backup/actor`. |

Main finding: the best observed run is now **GRPO K=8 with `BETA=0.04`**, not
RLOO K=4. It reaches `57.54%` exact accuracy on the full test set, compared
with `47.16%` for the base model and `6.22%` for the default GRPO checkpoint.
The result is not fully robust across seeds, though: seed repeats for
`grpo-k8-beta-004` produced `57.54%`, `56.25%`, `55.65%`, and `48.82%` exact
accuracy.

## Full Experiment Ledger

This table merges the refreshed W&B export, the handwritten notes in
`experiment_log.md`, and the later experiment-queue evaluations. W&B reward/KL
values are Tunix logged metrics, not held-out GSM8K accuracy. The held-out
column comes from explicit `evaluate.py` runs. The current W&B export covers all
training runs listed here; base-model eval has no W&B run because no training was
performed.

| Experiment | W&B run | State | Step | Runtime h | Config from notes | Held-out eval from notes | W&B eval KL | W&B train KL | W&B eval reward | W&B eval check_answer | W&B eval format | URL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base model | none | evaluated | - | not recorded | `google/gemma-3-1b-it`, no LoRA restore, greedy full-test eval | full 622/1319, acc 47.16%, partial 49.43%, format 4.55% | not applicable | not applicable | not applicable | not applicable | not applicable | not applicable |
| Initial stopped run | initial-train-stopped | crashed | 126 | 0.00 | early crashed run | No held-out eval recorded | -0.004 | 0.022 | 0.109 | 0.033 | exact 0.168, approx -0.571 | [link](https://wandb.ai/juliadima23-none/tunix/runs/mlfj1jws) |
| Baseline/default GRPO | training-baseline | finished | 3364 | 4.97 | default GRPO, K=2, beta 0.08, 3364 steps | 33/64, acc 51.56%, partial 53.12%, format 6.25%; full 82/1319, acc 6.22%, partial 6.37%, format 11.75% | 0.863 | 1.632 | 0.443 | -0.424 | exact 1.424, approx 0.721 | [link](https://wandb.ai/juliadima23-none/tunix/runs/keeqqs5j) |
| Length penalty | length-penalty-w1-target220 | finished | 3364 | 5.06 | length penalty weight 1.0, target 220, max 2.0, beta 0.08 | 29/64, acc 45.31%, partial 46.88%, format 78.12% | 0.228 | 0.362 | 1.294 | 1.267 | exact 2.475, approx 2.059 | [link](https://wandb.ai/juliadima23-none/tunix/runs/xcw4mqpe) |
| Higher KL beta | Beta = 0.12 | finished | 3364 | 5.57 | beta 0.12 | 30/64, acc 46.88%, partial 48.44%, format 64.06% | 0.282 | 0.308 | 0.997 | 0.554 | exact 1.608, approx 1.217 | [link](https://wandb.ai/juliadima23-none/tunix/runs/ki3dvvna) |
| RLOO K=2 | rloo-k2 | finished | 3364 | 1.50 | advantage estimator rloo, K=2, beta 0.08 | 64-example evals at steps 2000/2500/3000/3364 all 0/64; full step 3364 eval 0/1319, acc 0.00%, partial 0.00%, format 0.00% | 0.000 | 0.000 | -0.625 | 0.000 | exact 0.000, approx -2.500 | [link](https://wandb.ai/juliadima23-none/tunix/runs/xfxe4wfj) |
| RLOO K=4 half-compute | rloo-k4-halfcompute | finished | 1682 | 1.59 | rloo, K=4, NUM_BATCHES 1869, beta 0.08 | 35/64, acc 54.69%, partial 60.94%, format 89.06% | 0.042 | 0.178 | 1.673 | 1.241 | exact 2.563, approx 2.076 | [link](https://wandb.ai/juliadima23-none/tunix/runs/ah5b2rex) |
| RLOO K=4 reduced format rewards | clean-cosmos-22 | finished | 1682 | 1.70 | rloo, K=4, NUM_BATCHES 1869, beta 0.08, reduced format rewards | 33/64 acc 51.56%; full 669/1319, acc 50.72%, partial 54.36%, format 88.48% | 0.062 | 0.129 | 1.080 | 1.205 | exact 1.309, approx 1.047 | [link](https://wandb.ai/juliadima23-none/tunix/runs/4l9te5og) |
| RLOO K=4 3k changed/reduced format rewards | apricot-yogurt-24 | finished | 3364 | 7.53 | rloo, K=4, NUM_BATCHES 3738, beta 0.08, exact format 1.0, approximate format removed | 82/1319, acc 6.22%, partial 6.37%, format 11.75% | 0.272 | 0.488 | 0.869 | 1.143 | exact 0.678 | [link](https://wandb.ai/juliadima23-none/tunix/runs/xavj511i) |
| RLOO K=4 beta 0.05 | rloo-k4-beta-005 | finished | 1682 | 1.66 | rloo, K=4, NUM_BATCHES 1869, beta 0.05, original rewards | 698/1319, acc 52.92%, partial 55.95%, format 90.14% | 0.039 | 0.148 | 1.716 | 1.267 | exact 2.647, approx 2.172 | [link](https://wandb.ai/juliadima23-none/tunix/runs/au2sbl0j) |
| Conservative GRPO updates | stability checks | finished | 3364 | 3.94 | learning rate 1e-6, beta 0.10, temp 0.7, top_p 0.95 | 24/64, acc 37.50%, partial 40.62%, format 70.31% | 0.351 | 0.125 | 0.811 | 0.353 | exact 2.066, approx 1.976 | [link](https://wandb.ai/juliadima23-none/tunix/runs/26go0t7k) |
| RLOO K=8 unnormalized | rloo-k8 | finished | 3364 | about 4.5+ | rloo, K=8, unnormalized steps | step 448: 29/64, acc 45.31%, partial 46.88%, format 92.19%; final about 3k: 2/64, acc 3.12%, partial 6.25%, format 12.50% | 0.672 | 0.521 | -0.240 | 0.098 | exact 0.389, approx -1.570 | [link](https://wandb.ai/juliadima23-none/tunix/runs/qf0ukfzo) |
| GRPO K=4 normalized | grpo-k4 | finished | 1682 | not recorded | grpo, K=4, NUM_BATCHES 1869, beta 0.08, LR 3e-6, seed 42 | 651/1319, acc 49.36%, partial 52.24%, format 89.16% | 0.036 | 0.271 | 1.635 | 1.054 | exact 2.599, approx 2.156 | [link](https://wandb.ai/juliadima23-none/tunix/runs/j3wgeecs) |
| GRPO K=8 normalized | grpo-k8 | finished | 841 | not recorded | grpo, K=8, NUM_BATCHES 935, beta 0.08, LR 3e-6, seed 42 | 745/1319, acc 56.48%, partial 58.61%, format 88.93% | 0.118 | 0.097 | 1.803 | 1.380 | exact 2.733, approx 2.259 | [link](https://wandb.ai/juliadima23-none/tunix/runs/t4sjv8aw) |
| RLOO K=8 normalized | rloo-k8-normalized | finished | 841 | not recorded | rloo, K=8, NUM_BATCHES 935, beta 0.08, LR 3e-6, seed 42, denser checkpointing | 735/1319, acc 55.72%, partial 58.15%, format 88.17% | 0.092 | 0.098 | 1.772 | 1.437 | exact 2.641, approx 2.161 | [link](https://wandb.ai/juliadima23-none/tunix/runs/dj9e80zy) |
| GRPO K=8 beta 0.04 | grpo-k8-beta-004 | finished | 841 | not recorded | grpo, K=8, NUM_BATCHES 935, beta 0.04, LR 3e-6, seed 42 | 759/1319, acc 57.54%, partial 59.36%, format 91.89% | 0.120 | 0.057 | 1.841 | 1.411 | exact 2.785, approx 2.309 | [link](https://wandb.ai/juliadima23-none/tunix/runs/h4or93lw) |
| GRPO K=8 beta 0.12 | grpo-k8-beta-012 | finished | 841 | not recorded | grpo, K=8, NUM_BATCHES 935, beta 0.12, LR 3e-6, seed 42 | 729/1319, acc 55.27%, partial 58.23%, format 86.58% | 0.093 | 0.081 | 1.754 | 1.425 | exact 2.605, approx 2.137 | [link](https://wandb.ai/juliadima23-none/tunix/runs/mbx4rs5b) |
| GRPO K=8 LR 1e-6 | grpo-k8-lr1e-6 | finished | 841 | not recorded | grpo, K=8, NUM_BATCHES 935, beta 0.08, LR 1e-6, seed 42 | 688/1319, acc 52.16%, partial 55.12%, format 89.08% | 0.038 | 0.033 | 1.686 | 1.178 | exact 2.629, approx 2.185 | [link](https://wandb.ai/juliadima23-none/tunix/runs/27jooomc) |
| GRPO K=8 LR 5e-6 | grpo-k8-lr5e-6 | finished | 841 | not recorded | grpo, K=8, NUM_BATCHES 935, beta 0.08, LR 5e-6, seed 42 | 715/1319, acc 54.21%, partial 57.24%, format 92.95% | 0.226 | 0.143 | 1.837 | 1.337 | exact 2.840, approx 2.343 | [link](https://wandb.ai/juliadima23-none/tunix/runs/opwer4y0) |
| GRPO K=8 seed 1 | grpo-k8-seed1 | finished | 841 | not recorded | grpo, K=8, NUM_BATCHES 935, beta 0.08, LR 3e-6, seed 1 | 669/1319, acc 50.72%, partial 53.75%, format 91.13% | 0.156 | 0.162 | 1.866 | 1.428 | exact 2.840, approx 2.347 | [link](https://wandb.ai/juliadima23-none/tunix/runs/xbjrv6hx) |
| GRPO K=8 beta 0.04 seed 1 | grpo-k8-beta-004-seed1 | finished | 841 | not recorded | grpo, K=8, NUM_BATCHES 935, beta 0.04, LR 3e-6, seed 1 | 742/1319, acc 56.25%, partial 58.23%, format 93.33% | 0.129 | 0.210 | 2.031 | 1.828 | exact 2.872, approx 2.387 | [link](https://wandb.ai/juliadima23-none/tunix/runs/xjjwx2uf) |
| GRPO K=8 beta 0.04 seed 2 | grpo-k8-beta-004-seed2 | finished | 841 | not recorded | grpo, K=8, NUM_BATCHES 935, beta 0.04, LR 3e-6, seed 2 | 734/1319, acc 55.65%, partial 58.38%, format 90.83% | 0.094 | 0.129 | 1.822 | 1.461 | exact 2.701, approx 2.243 | [link](https://wandb.ai/juliadima23-none/tunix/runs/bdgto6gu) |
| GRPO K=8 beta 0.04 seed 3 | grpo-k8-beta-004-seed3 | finished | 841 | not recorded | grpo, K=8, NUM_BATCHES 935, beta 0.04, LR 3e-6, seed 3 | 644/1319, acc 48.82%, partial 52.01%, format 90.07% | 0.151 | 0.216 | 1.712 | 1.194 | exact 2.669, approx 2.207 | [link](https://wandb.ai/juliadima23-none/tunix/runs/f5w759cd) |


### Rankings

Do not compare 64-example evals directly with full 1319-example evals. The full
test set is the better signal where available.

Full-test top results after all queue experiments:

| Rank | Run | Result | Notes |
| ---: | --- | --- | --- |
| 1 | `grpo-k8-beta-004` | `759/1319`, `57.54%` acc, `59.36%` partial, `91.89%` format | Best single run, seed 42. |
| 2 | `grpo-k8` | `745/1319`, `56.48%` acc, `58.61%` partial, `88.93%` format | Best estimator/K matrix result. |
| 3 | `grpo-k8-beta-004-seed1` | `742/1319`, `56.25%` acc, `58.23%` partial, `93.33%` format | Robustness repeat. |
| 4 | `rloo-k8-normalized` | `735/1319`, `55.72%` acc, `58.15%` partial, `88.17%` format | Best RLOO K=8 normalized result. |
| 5 | `grpo-k8-beta-004-seed2` | `734/1319`, `55.65%` acc, `58.38%` partial, `90.83%` format | Robustness repeat. |
| 6 | `rloo-k4-beta-005` | `698/1319`, `52.92%` acc, `55.95%` partial, `90.14%` format | Previous best full-test result. |
| - | `rloo-k2` | `0/1319`, `0.00%` acc, `0.00%` partial, `0.00%` format | Collapsed completely; included as a failure-mode reference, not a contender. |

Older 64-example eval highlights:

| Rank | Run | Result | Notes |
| ---: | --- | --- | --- |
| 1 | RLOO K=4 half-compute | `35/64`, `54.69%` acc, `60.94%` partial, `89.06%` format | Best small-eval result in early notes. |
| 2 | Baseline/default GRPO | `33/64`, `51.56%` acc, `53.12%` partial, `6.25%` format | Recorded baseline evaluation. |
| 2 | RLOO K=4 reduced format rewards | `33/64`, `51.56%` acc, `54.69%` partial, `89.06%` format | Same exact accuracy as baseline, much higher format accuracy. |
| 4 | Higher KL beta `BETA=0.12` | `30/64`, `46.88%` acc, `48.44%` partial, `64.06%` format | Lower than baseline on exact accuracy. |
| 5 | Length penalty | `29/64`, `45.31%` acc, `46.88%` partial, `78.12%` format | Format improved, exact accuracy dropped. |


## Current Repository Layout

```text
README.md
exam_2026_v2_questions.pdf
logs/
  rloo_k2_artifacts.zip
  rloo_k4_halfcompute_artifacts.zip
  tensorboard/
report/
  main.tex
  training_curves.png
  reward_breakdown.png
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
    run_experiment_queue.sh
    eval_grpo_k8_sweeps.sh
    eval_grpo_k8_beta004_seeds.sh
    README.md
```

Queue artifacts from the final experiment run were bundled outside the repo at:

```text
~/tpu-2026-runs/logs/experiment_queue_artifacts_20260614-154442.zip
```

That zip includes queue logs, per-run logs, eval logs/results, status markers,
script snapshots, and checkpoint manifests. It intentionally excludes checkpoint
weights because `~/tpu-2026-runs/ckpts` was about 7.3 GB.

## Branch Consolidation Notes

| Branch | What mattered | Current outcome |
|--------|---------------|-----------------|
| `origin/main` | Base Tunix/JAX scripts and original report assets. | Kept as the baseline project layout. |
| `origin/feat/unify-experiments` | `experiments/` registry, `analysis/` W&B/CI scripts, tests, and the project-level README structure. | Not present in this checkout, but useful as the research-artifact template. |
| `origin/rloo-advantage-estimator` | RLOO estimator support and K controls. | Integrated through `ADVANTAGE_ESTIMATOR`, `NUM_GENERATIONS`, and queue profiles. |
| `origin/rloo-k4-reduced-format-rewards` | RLOO K=4 reduced-format reward run and result discussion. | Superseded by later full-test comparisons; previous best RLOO K=4 beta 0.05 remains in the benchmark table. |
| `origin/beta_and_length_constraints` | Beta and length/reward-shaping experiments plus portable W&B behavior. | Beta is now env-configurable and swept in the queue; length penalty remains configurable. |
| `origin/exp/stability-tuning` | Conservative GRPO settings such as lower LR / higher beta. | Logged in earlier experiment notes; not the winning path. |
| `origin/experiment-queue-runner` / `experiment-queue-runner` | Sequential tmux experiment queue, full-test comparisons, GRPO K=8 sweeps, and seed robustness checks. | Current branch. This is where the latest results were produced. |

## Running Experiments on This Branch

Single training run:

```bash
cd tpu-2026-main/scripts
./run_tmux.sh
```

Named queue profile:

```bash
cd tpu-2026-main/scripts
./run_experiment_queue.sh compare
./run_experiment_queue.sh auto
./run_experiment_queue.sh grpo-k8-beta004-seeds
```

Full-test evaluation of a checkpoint:

```bash
cd tpu-2026-main/scripts
NUM_TEST_BATCHES=1319 DATA_SOURCE=kaggle python evaluate.py \
  --preset greedy \
  --source kaggle \
  --ckpt-dir ~/tpu-2026-runs/ckpts/grpo-k8-beta-004/actor \
  --step 841
```

See [tpu-2026-main/scripts/README.md](tpu-2026-main/scripts/README.md) for the
actual queue sequence and final result tables.

## Creating Research Artifacts

The multi-agent reference repo was useful because it committed the evidence
behind the claims. For this project, the evidence now lives in three places:

| Artifact type | Location |
|---------------|----------|
| Human experiment notes | `/home/ext_iuliaelisa15_gmail_com/experiment_log.md` |
| W&B export CSV/JSON | `/home/ext_iuliaelisa15_gmail_com/wandb_export/` |
| Queue logs/evals/script snapshots | `~/tpu-2026-runs/logs/experiment_queue_artifacts_20260614-154442.zip` |

The local W&B export script used for this work is
`/home/ext_iuliaelisa15_gmail_com/export_wandb_runs.py`. It exports the project
`juliadima23-none/tunix` into `project.csv`, `project_flat.csv`, and
`project_runs.json`:

```bash
python /home/ext_iuliaelisa15_gmail_com/export_wandb_runs.py
```

The `origin/feat/unify-experiments` branch contains the cleaner artifact
pipeline that should be merged if we want every run represented as a registry
entry:

```text
experiments/*/config.env
experiments/*/results.md
analysis/fetch_wandb.py
analysis/bootstrap_ci.py
analysis/degenerate_groups.py
tests/test_experiment_manifests.py
```

Once those folders are merged, the intended workflow is:

1. Export W&B time-series CSVs:

```bash
python analysis/fetch_wandb.py --project ENTITY/PROJECT
```

2. Generate per-prompt eval artifacts from checkpoints:

```bash
cd tpu-2026-main/scripts
python evaluate.py \
  --preset greedy \
  --source kaggle \
  --ckpt-dir ~/tpu-2026-runs/ckpts/grpo-k8-beta-004/actor \
  --step 841 \
  --out ../../experiments/grpo_k8_beta_004/eval_results/full_test_s841
```

3. Compute uncertainty from per-prompt CSVs:

```bash
python analysis/bootstrap_ci.py
```

4. Diagnose zero-signal reward groups from W&B CSVs:

```bash
python analysis/degenerate_groups.py
```


## Validation

Checks used on this branch:

```bash
python3 -m py_compile tpu-2026-main/scripts/config.py tpu-2026-main/scripts/data.py tpu-2026-main/scripts/train.py
python3 -m py_compile tpu-2026-main/scripts/evaluate.py
bash -n tpu-2026-main/scripts/run_tmux.sh
bash -n tpu-2026-main/scripts/run_experiment_queue.sh
bash -n tpu-2026-main/scripts/eval_grpo_k8_sweeps.sh
bash -n tpu-2026-main/scripts/eval_grpo_k8_beta004_seeds.sh
```

If `analysis/` and `tests/` are merged from `origin/feat/unify-experiments`, add:

```bash
python3 -m py_compile analysis/fetch_wandb.py analysis/bootstrap_ci.py analysis/degenerate_groups.py
python3 -m unittest discover -s tests
```
