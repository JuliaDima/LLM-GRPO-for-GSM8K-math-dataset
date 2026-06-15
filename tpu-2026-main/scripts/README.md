# GRPO finetuning of Gemma-3-1b on GSM8K

GRPO/RLOO finetuning experiments for `google/gemma-3-1b-it` on GSM8K using Tunix/JAX, LoRA, TensorBoard, and optional W&B logging.

This script-level README explains the training/evaluation code and records the queue-run experiments. The project-level branch/layout/artifact registry is in [`../../README.md`](../../README.md).

---

## 1. The task

Teach a small instruction-tuned LLM (`google/gemma-3-1b-it`) to solve
grade-school math word problems (the GSM8K dataset). We do this by
**reinforcement learning from a programmatic reward**, not from human
preferences:

- The policy generates a chain-of-thought followed by a numeric answer in a
  fixed template.
- Reward functions check the format and the number — no human labels, no
  learned reward model.
- We update the policy with **GRPO** (Group Relative Policy Optimisation),
  the algorithm introduced in DeepSeek-Math.

## 2. GRPO in two minutes

Recall PPO. For each prompt `x` you sample a completion `y ~ π_θ(·|x)`, compute
a scalar reward `r`, estimate an advantage `A` using a learned value function
`V_φ(x)`, and update the policy with the clipped surrogate

  L_PPO(θ) = E[ min( ρ·A,  clip(ρ, 1-ε, 1+ε)·A ) ]

where `ρ = π_θ(y|x) / π_old(y|x)` is the importance ratio.

GRPO removes the value network. Instead, for each prompt you sample a **group**
of `G` completions `{y_i}`, get rewards `{r_i}`, and define each advantage as
the **z-score within the group**:

  A_i = (r_i − mean(r)) / std(r)

So "good" simply means "better than its siblings". Then it uses the same
PPO-clipped surrogate plus a KL penalty to a fixed reference policy `π_ref`:

  L_GRPO(θ) = − E[ clipped-surrogate(ρ_i, A_i) ]  +  β · KL(π_θ ‖ π_ref)

Why GRPO over PPO?
- No critic to train ⇒ less memory, fewer bugs, no value-function bootstrapping.
- The group baseline cancels prompt-level reward bias.
- It works particularly well when the reward is sparse and you can afford to
  draw several samples per prompt — exactly the math/reasoning setting.

Glossary:
| Symbol | Code name        | Meaning                                            |
|--------|------------------|----------------------------------------------------|
| G      | `NUM_GENERATIONS`| group size — completions per prompt                |
| μ      | `NUM_ITERATIONS` | PPO-style inner passes per batch                   |
| β      | `BETA`           | KL coefficient — anchors policy to π_ref           |
| ε      | `EPSILON`        | importance-ratio clip range                        |

### Why LoRA?
Full finetuning of every weight would be expensive **and** would drift the
policy far from the base, blowing up KL. LoRA freezes the base model and learns
small low-rank adapters on attention/MLP projections. The reference model is
just the base model with the adapters disabled, so KL is well-defined and
naturally small. Cheap, stable, standard.

### Why so many reward terms?
The "real" reward is whether the answer is correct, but that is binary and
sparse — early in training every rollout gets 0 and the policy gets no signal.
We add cheap shaping rewards for matching the output template (and partial
matches). This is reward shaping; the danger is **reward hacking** (the model
learns to make the format right but ignores the math), so you watch the
correctness reward in W&B as the real success metric.

## 3. File map

| File              | Role |
|-------------------|------|
| `config.py`       | All hyperparameters and paths. Single source of truth. |
| `data.py`         | GSM8K loading, prompt template, train/val/test split. |
| `rewards.py`      | The four reward functions and the regexes that parse outputs. |
| `model.py`        | Download Gemma weights, build the JAX mesh, wrap with LoRA, load tokenizer. |
| `evaluate.py`     | Standalone evaluation: accuracy / partial accuracy / format accuracy. |
| `chat.py`         | Interactive REPL that loads a checkpoint and lets you prompt the trained policy. |
| `train.py`        | Main entry point: assembles the RL cluster and runs `GRPOLearner.train`. |
| `run_tmux.sh`     | Launches one `train.py` run inside a detached `tmux` session. |
| `run_experiment_queue.sh` | Runs named experiment profiles sequentially in `tmux`, writes checkpoints/logs/status markers, and can select follow-up sweeps. |
| `eval_grpo_k8_sweeps.sh` | Full-test evaluation driver for the GRPO K=8 beta/LR sweep checkpoints. |
| `eval_grpo_k8_beta004_seeds.sh` | Full-test evaluation driver for the GRPO K=8 beta 0.04 seed-repeat checkpoints. |

Each script imports from `config.py`. Tune one knob, every script sees it.

## 4. Setup (already done on this machine)

```bash
source ~/venvs/tunix/bin/activate
cd ~/tpu-2026
# Required env (in .env): WANDB_API_KEY, HF_TOKEN, KAGGLE_USERNAME, KAGGLE_KEY
```

## 5. Running training without losing it when the shell dies

**Always run inside `tmux`.** A bare `python train.py` is tied to your shell's
process group; closing the shell sends SIGHUP and the training dies (this is
exactly what just happened).

```bash
cd ~/tpu-2026/scripts
./run_tmux.sh                    # starts a fresh run in session "tunix"
# detach:    Ctrl-b  d
# reattach:  tmux attach -t tunix
# stop:      tmux kill-session -t tunix
```

If you prefer to do it yourself:
```bash
tmux new -s tunix
source ~/venvs/tunix/bin/activate && cd ~/tpu-2026/scripts
python train.py
# Ctrl-b d to detach
```

## 6. Combined experiment queue record

This section records the combined experiment queue we ran, what it compared,
and what the results were. It is written as an experiment log, not as setup
instructions.

The goal was to stop guessing whether GRPO/RLOO and K=4/K=8 were best. We ran a
compute-normalised candidate matrix first, evaluated it on the full GSM8K test
set, then swept beta/LR only for the winner.

### Compute normalisation

The comparison kept the main rollout budget roughly fixed as
`MAX_STEPS * NUM_GENERATIONS`:

| K | `NUM_GENERATIONS` | `NUM_BATCHES` | Approx. `MAX_STEPS` | Sampled completions |
|---|-------------------|---------------|----------------------|---------------------|
| 2 | 2                 | 3738          | 3364                 | 6728                |
| 4 | 4                 | 1869          | 1682                 | 6728                |
| 8 | 8                 | 935           | 841                  | 6728                |

This is a rollout-compute normalisation, not a perfect wall-clock
normalisation. K=8 has fewer optimisation steps than K=4, but each step samples
more completions.

### Queue that was run

The queue was launched with the automatic profile:

```bash
./run_experiment_queue.sh auto
```

That profile trained the missing candidates, evaluated them on the full test set
(`NUM_TEST_BATCHES=1319`), compared them against the existing best RLOO K=4
checkpoint, selected the winner, then ran the winner's follow-up sweep.

Output locations:

| Output | Path |
|--------|------|
| Queue log | `~/LLM-GRPO-for-GSM8K-math-dataset/tpu-2026-main/scripts/experiment_queue.log` |
| Per-run logs | `~/tpu-2026-runs/logs/` |
| Checkpoints | `~/tpu-2026-runs/ckpts/` |
| Eval logs/results | `~/tpu-2026-runs/evals/` |
| Status markers | `~/tpu-2026-runs/status/` |
| TensorBoard | `~/tpu-2026-runs/tensorboard/` |

### Full-test reference evals

Before comparing the queue variants, we also evaluated the base model and the
original default GRPO checkpoint on the same full GSM8K test set
(`NUM_TEST_BATCHES=1319`, greedy decoding):

| Model/checkpoint | Checkpoint step | Correct | Acc | Partial | Format | Notes |
|------------------|---:|---:|---:|---:|---:|-------|
| Base `google/gemma-3-1b-it` | - | `622/1319` | `47.16%` | `49.43%` | `4.55%` | `evaluate.py --no-restore` |
| Baseline/default GRPO | 3364 | `82/1319` | `6.22%` | `6.37%` | `11.75%` | Restored from `logs/ckpts_backup/actor`. |

Result files:

```text
/home/ext_iuliaelisa15_gmail_com/tpu-2026-runs/evals/base-full.result
/home/ext_iuliaelisa15_gmail_com/tpu-2026-runs/evals/baseline-default-grpo-backup-full.result
```

### Candidate matrix

| Run | Config | Notes |
|-----|--------|-------|
| `grpo-k4` | `ADVANTAGE_ESTIMATOR=grpo`, `NUM_GENERATIONS=4`, `NUM_BATCHES=1869`, `BETA=0.08`, `LEARNING_RATE=3e-6` | GRPO K=4 at matched rollout budget. |
| `grpo-k8` | `ADVANTAGE_ESTIMATOR=grpo`, `NUM_GENERATIONS=8`, `NUM_BATCHES=935`, `BETA=0.08`, `LEARNING_RATE=3e-6` | GRPO K=8 at matched rollout budget. |
| `rloo-k8-normalized` | `ADVANTAGE_ESTIMATOR=rloo`, `NUM_GENERATIONS=8`, `NUM_BATCHES=935`, `BETA=0.08`, `LEARNING_RATE=3e-6`, `SAVE_INTERVAL_STEPS=200`, `MAX_TO_KEEP=8` | RLOO K=8 at matched rollout budget with denser checkpoints. |
| `rloo-k4-beta-005-existing` | Existing checkpoint at `/home/ext_carlamuntean8_gmail_com/tpu-2026-runs/ckpts/rloo-k4-beta-005/actor` | Previous best full-test RLOO K=4 run. |

Full-test candidate results:

| Rank | Run | Checkpoint step | Correct | Acc | Partial | Format |
|---:|-----|---:|---:|---:|---:|---:|
| 1 | `grpo-k8` | 841 | `745/1319` | `56.48%` | `58.61%` | `88.93%` |
| 2 | `rloo-k8-normalized` | 841 | `735/1319` | `55.72%` | `58.15%` | `88.17%` |
| 3 | `rloo-k4-beta-005-existing` | 1682 | `698/1319` | `52.92%` | `55.95%` | `90.14%` |
| 4 | `grpo-k4` | 1682 | `651/1319` | `49.36%` | `52.24%` | `89.16%` |

The matrix winner was `grpo-k8`, so the queue ran the GRPO K=8 follow-up sweep.

### GRPO K=8 follow-up sweep

| Run | Config change from `grpo-k8` |
|-----|------------------------------|
| `grpo-k8-seed1` | `SHUFFLE_SEED=1` |
| `grpo-k8-beta-004` | `BETA=0.04` |
| `grpo-k8-beta-012` | `BETA=0.12` |
| `grpo-k8-lr1e-6` | `LEARNING_RATE=1e-6` |
| `grpo-k8-lr5e-6` | `LEARNING_RATE=5e-6` |

Full-test sweep results:

| Rank | Run | Checkpoint step | Correct | Acc | Partial | Format |
|---:|-----|---:|---:|---:|---:|---:|
| 1 | `grpo-k8-beta-004` | 841 | `759/1319` | `57.54%` | `59.36%` | `91.89%` |
| 2 | `grpo-k8` | 841 | `745/1319` | `56.48%` | `58.61%` | `88.93%` |
| 3 | `grpo-k8-beta-012` | 841 | `729/1319` | `55.27%` | `58.23%` | `86.58%` |
| 4 | `grpo-k8-lr5e-6` | 841 | `715/1319` | `54.21%` | `57.24%` | `92.95%` |
| 5 | `grpo-k8-lr1e-6` | 841 | `688/1319` | `52.16%` | `55.12%` | `89.08%` |
| 6 | `grpo-k8-seed1` | 841 | `669/1319` | `50.72%` | `53.75%` | `91.13%` |

The best single run so far is `grpo-k8-beta-004`:

```bash
ADVANTAGE_ESTIMATOR=grpo
NUM_GENERATIONS=8
NUM_BATCHES=935
BETA=0.04
LEARNING_RATE=3e-6
SHUFFLE_SEED=42
```

It improved over the original `grpo-k8` by 14 exact answers on the full test
set: `759/1319` vs `745/1319`. It also beats the base model by 137 exact
answers (`759/1319` vs `622/1319`) and the default GRPO checkpoint by 677 exact
answers (`759/1319` vs `82/1319`).

### Robustness check for the best config

Because the original `grpo-k8-seed1` run was much weaker than seed 42, we added
three seed repeats for the current best config, `grpo-k8-beta-004`.

Training profile added:

```bash
./run_experiment_queue.sh grpo-k8-beta004-seeds
```

It trained:

| Run | Config |
|-----|--------|
| `grpo-k8-beta-004-seed1` | `ADVANTAGE_ESTIMATOR=grpo`, `NUM_GENERATIONS=8`, `NUM_BATCHES=935`, `BETA=0.04`, `LEARNING_RATE=3e-6`, `SHUFFLE_SEED=1` |
| `grpo-k8-beta-004-seed2` | `ADVANTAGE_ESTIMATOR=grpo`, `NUM_GENERATIONS=8`, `NUM_BATCHES=935`, `BETA=0.04`, `LEARNING_RATE=3e-6`, `SHUFFLE_SEED=2` |
| `grpo-k8-beta-004-seed3` | `ADVANTAGE_ESTIMATOR=grpo`, `NUM_GENERATIONS=8`, `NUM_BATCHES=935`, `BETA=0.04`, `LEARNING_RATE=3e-6`, `SHUFFLE_SEED=3` |

Full-test seed-repeat results:

| Run | Checkpoint step | Correct | Acc | Partial | Format | Notes |
|-----|---:|---:|---:|---:|---:|-------|
| `grpo-k8-beta-004` | 841 | `759/1319` | `57.54%` | `59.36%` | `91.89%` | Seed 42 reference. |
| `grpo-k8-beta-004-seed1` | 841 | `742/1319` | `56.25%` | `58.23%` | `93.33%` | Close to the seed 42 result, with better format. |
| `grpo-k8-beta-004-seed2` | 841 | `734/1319` | `55.65%` | `58.38%` | `90.83%` | Slightly lower exact accuracy, similar partial. |
| `grpo-k8-beta-004-seed3` | 841 | `644/1319` | `48.82%` | `52.01%` | `90.07%` | Bad seed outlier. |

Across these four seeds, exact accuracy was `57.54%`, `56.25%`, `55.65%`, and
`48.82%`. The best single run remains `grpo-k8-beta-004` with seed 42, but the
seed-3 result shows the config is not fully robust.


## 7. Resuming after a crash

Two pieces of state need to be resumed independently:

1. **Model + optimizer** — Tunix uses Orbax. Pointing `CKPT_DIR` at a
   directory that already contains step subfolders (`1/`, `500/`, `1000/`, …)
   makes the trainer restart from the latest one. Your last checkpoint is
   step **1000** (saved 09:58 today) at `/tmp/content/ckpts/actor/1000/`.

   ⚠️ `/tmp` is volatile. Copy somewhere safe before restarting:
   ```bash
   cp -r /tmp/content/ckpts ~/tpu-2026/ckpts_backup
   ```

2. **W&B run** — to keep the same plots, pass the existing run id. Yours is
   `bnh9ttlt`:
   ```bash
   ./run_tmux.sh resume
   # equivalent to:  WANDB_RUN_ID=bnh9ttlt python train.py --wandb-run-id bnh9ttlt
   ```

## 8. Monitoring

You get two dashboards for free; pick whichever you prefer.

### 8a. Weights & Biases

`train.py` calls `wandb.init` before constructing the trainer (working around
a Tunix bug where init-during-cluster-construction sometimes hangs). The
project + entity are read from `config.py`:

```python
WANDB_PROJECT = "tunix"
WANDB_ENTITY  = "milindsarkaryt-iiser-mohali"
```

To **resume** an existing run, pass its id (`./run_tmux.sh resume` does this
for you with `WANDB_RUN_ID=bnh9ttlt`). To start a fresh run instead, just
launch with no run id. The `entity` and `project` must match the existing
run, otherwise wandb will say "run does not exist" — that's the bug we hit
the first time.

### 8b. TensorBoard (running on a remote TPU VM)

Tunix writes scalar events to `TENSORBOARD_DIR` (`/tmp/content/tmp/tensorboard/grpo`)
every 20 steps. To view them from your laptop you need two things:

**1. A TensorBoard server on the TPU VM, bound to localhost.** Bind to
`127.0.0.1` (not `0.0.0.0`) — the VM has a public IP and you don't want
TensorBoard reachable from the internet.

```bash
# On the TPU VM, in any tmux pane (or with nohup so it survives shell exit):
nohup tensorboard \
    --logdir /tmp/content/tmp/tensorboard/grpo \
    --port 6006 --host 127.0.0.1 \
    > ~/tpu-2026/scripts/tb.log 2>&1 &
disown
```

**2. An SSH/IAP tunnel from your laptop to the VM**, mapping local `:6006`
to remote `:6006`:

```bash
gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" \
    --project="$PROJECT_ID" --zone="$ZONE" \
    --tunnel-through-iap \
    -- -L 6006:localhost:6006 -N
```

Then open `http://localhost:6006/#timeseries` in your laptop browser. The
tunnel forwards your local port to the TB server inside the VM. Refresh
every ~20s; Tunix flushes metrics every `flush_every_n_steps=20`.

Common gotchas:
- **"Refused to connect"**: nothing is listening on remote `:6006`. Check
  with `ss -tln | grep 6006` on the VM.
- **Wrong port**: the notebook's `%tensorboard` magic uses `--port=0`,
  which picks a *random* free port. If you've started TB that way, your
  tunnel won't find it. Kill it (`pkill -f tensorboard`) and restart on
  `:6006` as above.
- **TB doesn't survive a reboot**: it's not part of `train.py`. You can
  launch it from `bootstrap.sh` if you want it always on.

What to look for:
- Reward should rise over the first few hundred steps.
- KL should creep up but stay small (that's what `β` is for). If KL takes off,
  lower the learning rate or raise `BETA`.
- If only the format reward rises and the correctness reward stays flat,
  the model is reward-hacking — consider down-weighting the format terms.

## 9. Hyperparameter cheatsheet

| Knob                  | Default | Effect of increasing                                |
|-----------------------|---------|-----------------------------------------------------|
| `NUM_GENERATIONS` (G) | 2       | Lower-variance advantages, but G× more compute.     |
| `BETA` (β)            | 0.08    | Stronger anchor to base model — slower learning.    |
| `EPSILON` (ε)         | 0.2     | Larger trust region — faster but riskier updates.   |
| `LEARNING_RATE`       | 3e-6    | Standard knob; KL drift scales with this.           |
| `MAX_GRAD_NORM`       | 0.1     | Tight clipping; loosen if loss plateaus.            |
| `RANK` (LoRA)         | 64      | More adapter capacity, more KL drift potential.     |
| `TEMPERATURE`         | 0.9     | Diversity within each group of G rollouts.          |
| `ADVANTAGE_ESTIMATOR` | `grpo`  | Switches between GRPO and RLOO advantage estimates. |
| `NUM_BATCHES`         | 3738    | Controls effective training length; in these experiments it was adjusted to normalise rollout compute across K. |
| `SHUFFLE_SEED`        | 42      | Data shuffle seed; important for robustness checks. |
| `SAVE_INTERVAL_STEPS` | 500     | Orbax checkpoint cadence. We used 200 for RLOO K=8 to avoid missing useful early checkpoints. |
| `MAX_TO_KEEP`         | 4       | Number of checkpoints retained by the checkpoint manager. |

## 10. Standalone evaluation

To benchmark the *base* model (no training) before/after a run:
```bash
python evaluate.py --preset greedy
```
Greedy decoding gives a deterministic number you can compare against. Use
`--preset standard` for a sampling-based estimate.

## 11. Interactive chat with a trained checkpoint

Once a run has produced checkpoints, `chat.py` loads the base model, restores
the LoRA adapter from a chosen step, builds a sampler, and gives you a REPL.

```bash
cd ~/tpu-2026/scripts
source ~/venvs/tunix/bin/activate
python chat.py                          # default: step 3364, standard preset, GSM8K template on
python chat.py --step 3000 --preset greedy
python chat.py --no-template            # plain prompting, no GSM8K wrapping
python chat.py --no-restore             # base model only — useful as a sanity baseline
```

Flags:

| Flag             | Default                                    | Purpose                                         |
|------------------|--------------------------------------------|-------------------------------------------------|
| `--ckpt-dir`     | `~/tpu-2026/ckpts_backup/actor`            | Directory of per-step checkpoint subfolders.    |
| `--step N`       | `3364`                                     | Which checkpoint to restore. `0` = latest.      |
| `--preset`       | `standard`                                 | One of `greedy` / `standard` / `liberal` (see `config.py`). |
| `--temperature`  | preset value                               | Override just temperature.                      |
| `--max-tokens`   | `TOTAL_GENERATION_STEPS`                   | Cap on completion length.                       |
| `--no-template`  | off                                        | Skip the GSM8K SYSTEM_PROMPT/TEMPLATE wrapping. |
| `--no-restore`   | off                                        | Use the base model only — no LoRA adapter.      |

REPL commands (type at the `>` prompt):

| Command          | Effect                                              |
|------------------|-----------------------------------------------------|
| `/preset NAME`   | Switch sampling preset on the fly.                  |
| `/temp X`        | Override temperature.                               |
| `/raw`           | Toggle GSM8K template wrapping.                     |
| `/step N`        | Hot-swap to a different checkpoint without exit.    |
| `/quit` (or empty line, Ctrl-D) | Exit.                                |

Notes:
- First generation triggers a JIT compile (~30–60 s). After that, prompts
  are fast.
- This policy was trained tightly on the GSM8K template, so it will tend to
  emit `<reasoning>...</reasoning><answer>N</answer>` no matter what you ask.
  Use `--no-template` for free-form prompting, but expect quality to drop on
  anything other than grade-school math word problems.
- For deterministic / reproducible answers (e.g. when grading), use
  `--preset greedy`. The other presets sample.

## 12. Common pitfalls

- **Closing the shell** — covered above. Use `tmux`.
- **`/tmp` cleared on reboot** — checkpoints disappear. Move them, or change
  `CKPT_DIR` to live under `$HOME`.
- **`wandb.init` hanging inside `RLCluster` construction** — known Tunix bug.
- **OOM at first step** — the first compile is the largest. If it dies, lower
  `MAX_PROMPT_LENGTH` or `TOTAL_GENERATION_STEPS` first; only touch the mesh
  shape if you really must.
