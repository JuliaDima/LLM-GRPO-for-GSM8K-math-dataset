#!/usr/bin/env bash
# Launch training inside a detached tmux session so closing your shell does
# NOT kill the run. Re-run this script and it just attaches to the session.
#
#   ./run_tmux.sh                # start (or attach)
#   ./run_tmux.sh resume         # resume the wandb run id below
#   tmux attach -t tunix         # reattach manually
#   tmux kill-session -t tunix   # stop everything

set -euo pipefail

SESSION="${SESSION:-tunix}"
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$SCRIPT_DIR/.." && pwd)
VENV="${VENV:-$HOME/venvs/tunix}"
WANDB_RUN_ID="${WANDB_RUN_ID:-}"
DATA_SOURCE="${DATA_SOURCE:-tfds}"
SHUFFLE_SEED="${SHUFFLE_SEED:-42}"
ADVANTAGE_ESTIMATOR="${ADVANTAGE_ESTIMATOR:-grpo}"
NUM_GENERATIONS="${NUM_GENERATIONS:-2}"
NUM_BATCHES="${NUM_BATCHES:-3738}"
BETA="${BETA:-0.08}"
EPSILON="${EPSILON:-0.2}"
LEARNING_RATE="${LEARNING_RATE:-3e-6}"
TEMPERATURE="${TEMPERATURE:-0.9}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:-50}"
NUM_TEST_BATCHES="${NUM_TEST_BATCHES:-64}"
SAVE_INTERVAL_STEPS="${SAVE_INTERVAL_STEPS:-500}"
MAX_TO_KEEP="${MAX_TO_KEEP:-4}"
LENGTH_PENALTY_WEIGHT="${LENGTH_PENALTY_WEIGHT:-0.0}"
LENGTH_PENALTY_TARGET_WORDS="${LENGTH_PENALTY_TARGET_WORDS:-220}"
LENGTH_PENALTY_MAX="${LENGTH_PENALTY_MAX:-2.0}"
CKPT_DIR="${CKPT_DIR:-/tmp/content/ckpts/}"
TENSORBOARD_DIR="${TENSORBOARD_DIR:-/tmp/content/tmp/tensorboard/grpo}"
WANDB_NAME="${WANDB_NAME:-}"
WANDB_LOG_TRAIN_METRICS="${WANDB_LOG_TRAIN_METRICS:-1}"
TRAIN_ENV="DATA_SOURCE=$DATA_SOURCE SHUFFLE_SEED=$SHUFFLE_SEED ADVANTAGE_ESTIMATOR=$ADVANTAGE_ESTIMATOR NUM_GENERATIONS=$NUM_GENERATIONS NUM_BATCHES=$NUM_BATCHES BETA=$BETA EPSILON=$EPSILON LEARNING_RATE=$LEARNING_RATE TEMPERATURE=$TEMPERATURE TOP_P=$TOP_P TOP_K=$TOP_K NUM_TEST_BATCHES=$NUM_TEST_BATCHES SAVE_INTERVAL_STEPS=$SAVE_INTERVAL_STEPS MAX_TO_KEEP=$MAX_TO_KEEP LENGTH_PENALTY_WEIGHT=$LENGTH_PENALTY_WEIGHT LENGTH_PENALTY_TARGET_WORDS=$LENGTH_PENALTY_TARGET_WORDS LENGTH_PENALTY_MAX=$LENGTH_PENALTY_MAX CKPT_DIR=$CKPT_DIR TENSORBOARD_DIR=$TENSORBOARD_DIR WANDB_NAME=$WANDB_NAME WANDB_LOG_TRAIN_METRICS=$WANDB_LOG_TRAIN_METRICS"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "Session '$SESSION' already exists — attaching."
  exec tmux attach -t "$SESSION"
fi

INNER="cd $REPO/scripts && source $VENV/bin/activate && env $TRAIN_ENV python -u train.py"
if [[ "${1:-}" == "resume" ]]; then
  if [[ -z "$WANDB_RUN_ID" ]]; then
    echo "Set WANDB_RUN_ID before running './run_tmux.sh resume'."
    exit 2
  fi
  INNER="cd $REPO/scripts && source $VENV/bin/activate && env $TRAIN_ENV WANDB_RUN_ID=$WANDB_RUN_ID python -u train.py --wandb-run-id $WANDB_RUN_ID"
fi

# Run under bash (not dash) so `source` works, and keep the shell alive on
# success/failure so we can read the output instead of tmux closing on us.
# Also tee output to a logfile in case we miss something on screen.
LOG="${LOG:-$REPO/scripts/train.log}"
CMD="bash -lc '$INNER 2>&1 | tee -a $LOG; echo; echo \"--- process exited (\$?) ---\"; exec bash'"

tmux new-session -d -s "$SESSION" "$CMD"
echo "Started tmux session '$SESSION'. Attach with: tmux attach -t $SESSION"
echo "Log file:                                tail -f $LOG"
