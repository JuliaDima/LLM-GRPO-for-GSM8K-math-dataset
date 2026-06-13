# Stability-Tuning Experiment

This branch is the first controlled follow-up to the baseline run. It keeps the
shared training protocol from `main`, including the configurable 5-hour wall
time cap and the same dataset / split setup, and changes only stability-related
training behavior.

## What changed

### Conservative GRPO updates

- `LEARNING_RATE`: `3e-6` -> `1e-6`
- `BETA`: `0.08` -> `0.10`
- `TEMPERATURE`: `0.9` -> `0.7`
- `TOP_P`: `1.0` -> `0.95`

These changes make policy updates smaller and keep the actor closer to the
reference model. The goal is to reduce unstable jumps in reward / KL while
still training under the same wall-clock budget.

### Keep compute profile closer to baseline

- `NUM_GENERATIONS` stays at `2`

This was left unchanged on purpose. Increasing group size would also change the
per-step rollout cost, which would make it harder to separate "stability" from
"more expensive sampling" in a fixed-budget comparison.

### Softer shaping, collapse guard, and length control

- approximate format penalties were reduced from `-0.5` per failed condition to
  `-0.15`
- a new `short_output_penalty` was added
- a new `long_output_penalty` was added

Why:

- the baseline shaping reward can punish malformed outputs quite aggressively
  early in training
- collapsed runs often produce extremely short or nearly empty completions
- some unstable runs can also drift toward overlong completions that waste the
  generation budget without improving correctness
- this branch softens the formatting punishments while directly penalizing both
  short-collapse and rambling-length failure modes

The short-output penalty is active when a completion is shorter than
`SHORT_OUTPUT_MIN_WORDS` and scales up to `SHORT_OUTPUT_PENALTY_MAX`.

The long-output penalty is active only after `LONG_OUTPUT_TARGET_WORDS`, so it
acts as a soft guardrail rather than suppressing ordinary reasoning traces.

### Checkpoint retention

- `MAX_TO_KEEP`: `4` -> `8`

This does not change optimization behavior. It just preserves more checkpoints
so that earlier stable states remain available if later training degrades.

## What stayed fixed

- same base model
- same reward structure categories
- same GSM8K train/test source configuration
- same train / eval split logic
- same eval cadence
- same shared wall-time control from `main`

## Hypothesis

This branch should trade some raw update speed for a lower chance of reward
hacking or collapse. If the hypothesis is right, we would expect:

- slower but steadier reward growth
- lower or smoother KL drift
- fewer very short completions
- fewer excessively long completions
- a better final checkpoint under the same practical compute budget
