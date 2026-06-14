#!/usr/bin/env bash
# Run a sequence of GRPO/RLOO experiments one after another in a single tmux
# session. This is for overnight controlled sweeps where each run should start
# only after the previous run exits successfully.
#
# Usage:
#   ./run_experiment_queue.sh                 # core queue in tmux
#   ./run_experiment_queue.sh core            # estimator/K matrix
#   ./run_experiment_queue.sh compare         # matrix, full eval, then stop
#   ./run_experiment_queue.sh auto            # matrix, full eval, then choose follow-up
#   ./run_experiment_queue.sh all             # all proposed experiments
#   ./run_experiment_queue.sh grpo-k4 grpo-k8 # explicit list
#
# Attach:
#   tmux attach -t experiment_queue

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$SCRIPT_DIR/.." && pwd)
VENV="${VENV:-$HOME/venvs/tunix}"
QUEUE_ROOT="${QUEUE_ROOT:-$HOME/tpu-2026-runs}"
QUEUE_SESSION="${QUEUE_SESSION:-experiment_queue}"
QUEUE_LOG="${QUEUE_LOG:-$SCRIPT_DIR/experiment_queue.log}"
PYTHON="${PYTHON:-python}"
QUEUE_EVAL_NUM_TEST_BATCHES="${QUEUE_EVAL_NUM_TEST_BATCHES:-1319}"
DEFAULT_RLOO_K4_CKPT_DIR="/home/ext_carlamuntean8_gmail_com/tpu-2026-runs/ckpts/rloo-k4-beta-005/actor"

if [[ "${1:-}" != "--worker" ]]; then
  if tmux has-session -t "$QUEUE_SESSION" 2>/dev/null; then
    echo "Session '$QUEUE_SESSION' already exists - attaching."
    exec tmux attach -t "$QUEUE_SESSION"
  fi

  args=("$@")
  quoted_args=""
  for arg in "${args[@]}"; do
    quoted_args+=" $(printf '%q' "$arg")"
  done

  worker_cmd="cd $(printf '%q' "$SCRIPT_DIR") && $(printf '%q' "$SCRIPT_DIR/run_experiment_queue.sh") --worker$quoted_args 2>&1 | tee -a $(printf '%q' "$QUEUE_LOG"); echo; echo '--- queue exited (\$?) ---'; exec bash"
  tmux new-session -d -s "$QUEUE_SESSION" "bash -lc $(printf '%q' "$worker_cmd")"
  echo "Started tmux session '$QUEUE_SESSION'. Attach with: tmux attach -t $QUEUE_SESSION"
  echo "Queue log: $QUEUE_LOG"
  exit 0
fi
shift

mkdir -p "$QUEUE_ROOT" "$QUEUE_ROOT/logs" "$QUEUE_ROOT/status" "$QUEUE_ROOT/ckpts" "$QUEUE_ROOT/tensorboard" "$QUEUE_ROOT/evals"

select_experiments() {
  local profile="${1:-core}"
  case "$profile" in
    minimal|matrix|core|compare|auto)
      echo "grpo-k4 grpo-k8 rloo-k8-normalized"
      ;;
    rloo-k4-followup|k4-followup)
      echo "rloo-k4-seed1 rloo-k4-beta-004 rloo-k4-beta-012 rloo-k4-beta005-lr1e-6 rloo-k4-beta005-lr5e-6"
      ;;
    rloo-k8-followup|k8-followup)
      echo "rloo-k8-seed1 rloo-k8-beta-004 rloo-k8-beta-012 rloo-k8-beta005-lr1e-6 rloo-k8-beta005-lr5e-6"
      ;;
    grpo-k4-followup)
      echo "grpo-k4-seed1 grpo-k4-beta-004 grpo-k4-beta-012 grpo-k4-lr1e-6 grpo-k4-lr5e-6"
      ;;
    grpo-k8-followup)
      echo "grpo-k8-seed1 grpo-k8-beta-004 grpo-k8-beta-012 grpo-k8-lr1e-6 grpo-k8-lr5e-6"
      ;;
    grpo-k8-beta004-seeds)
      echo "grpo-k8-beta-004-seed1 grpo-k8-beta-004-seed2 grpo-k8-beta-004-seed3"
      ;;
    all)
      echo "grpo-k4 grpo-k8 rloo-k8-normalized rloo-k4-seed1 rloo-k8-seed1 rloo-k4-beta-000 rloo-k4-beta-004 rloo-k4-beta-012 rloo-k8-beta-004 rloo-k8-beta-012 rloo-k4-beta005-lr1e-6 rloo-k4-beta005-lr5e-6 rloo-k8-beta005-lr1e-6 rloo-k8-beta005-lr5e-6"
      ;;
    *)
      echo "$*"
      ;;
  esac
}

if [[ $# -eq 0 ]]; then
  read -r -a EXPERIMENTS <<< "$(select_experiments core)"
elif [[ $# -eq 1 && ( "$1" == "minimal" || "$1" == "matrix" || "$1" == "core" || "$1" == "compare" || "$1" == "auto" || "$1" == "k4-followup" || "$1" == "k8-followup" || "$1" == "rloo-k4-followup" || "$1" == "rloo-k8-followup" || "$1" == "grpo-k4-followup" || "$1" == "grpo-k8-followup" || "$1" == "grpo-k8-beta004-seeds" || "$1" == "all" ) ]]; then
  if [[ "$1" == "compare" ]]; then
    AUTO_FOLLOWUP=1
    AUTO_EVAL_ONLY=1
  elif [[ "$1" == "auto" ]]; then
    AUTO_FOLLOWUP=1
  fi
  read -r -a EXPERIMENTS <<< "$(select_experiments "$1")"
else
  EXPERIMENTS=("$@")
fi

activate_env() {
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  if [[ -f "$HOME/.env" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$HOME/.env"
    set +a
  fi
}

configure_experiment() {
  local name="$1"

  DATA_SOURCE="kaggle"
  EPSILON="0.2"
  LENGTH_PENALTY_WEIGHT="0.0"
  LENGTH_PENALTY_TARGET_WORDS="220"
  LENGTH_PENALTY_MAX="2.0"
  TEMPERATURE="0.9"
  TOP_P="1.0"
  TOP_K="50"
  NUM_TEST_BATCHES="64"
  SHUFFLE_SEED="42"
  LEARNING_RATE="3e-6"
  SAVE_INTERVAL_STEPS="500"
  MAX_TO_KEEP="4"

  case "$name" in
    grpo-k4)
      ADVANTAGE_ESTIMATOR="grpo"
      NUM_GENERATIONS="4"
      NUM_BATCHES="1869"
      BETA="0.08"
      ;;
    grpo-k8)
      ADVANTAGE_ESTIMATOR="grpo"
      NUM_GENERATIONS="8"
      NUM_BATCHES="935"
      BETA="0.08"
      ;;
    grpo-k4-seed1)
      ADVANTAGE_ESTIMATOR="grpo"
      NUM_GENERATIONS="4"
      NUM_BATCHES="1869"
      BETA="0.08"
      SHUFFLE_SEED="1"
      ;;
    grpo-k8-seed1)
      ADVANTAGE_ESTIMATOR="grpo"
      NUM_GENERATIONS="8"
      NUM_BATCHES="935"
      BETA="0.08"
      SHUFFLE_SEED="1"
      ;;
    grpo-k4-beta-004)
      ADVANTAGE_ESTIMATOR="grpo"
      NUM_GENERATIONS="4"
      NUM_BATCHES="1869"
      BETA="0.04"
      ;;
    grpo-k4-beta-012)
      ADVANTAGE_ESTIMATOR="grpo"
      NUM_GENERATIONS="4"
      NUM_BATCHES="1869"
      BETA="0.12"
      ;;
    grpo-k8-beta-004)
      ADVANTAGE_ESTIMATOR="grpo"
      NUM_GENERATIONS="8"
      NUM_BATCHES="935"
      BETA="0.04"
      ;;
    grpo-k8-beta-004-seed1)
      ADVANTAGE_ESTIMATOR="grpo"
      NUM_GENERATIONS="8"
      NUM_BATCHES="935"
      BETA="0.04"
      SHUFFLE_SEED="1"
      ;;
    grpo-k8-beta-004-seed2)
      ADVANTAGE_ESTIMATOR="grpo"
      NUM_GENERATIONS="8"
      NUM_BATCHES="935"
      BETA="0.04"
      SHUFFLE_SEED="2"
      ;;
    grpo-k8-beta-004-seed3)
      ADVANTAGE_ESTIMATOR="grpo"
      NUM_GENERATIONS="8"
      NUM_BATCHES="935"
      BETA="0.04"
      SHUFFLE_SEED="3"
      ;;
    grpo-k8-beta-012)
      ADVANTAGE_ESTIMATOR="grpo"
      NUM_GENERATIONS="8"
      NUM_BATCHES="935"
      BETA="0.12"
      ;;
    grpo-k4-lr1e-6)
      ADVANTAGE_ESTIMATOR="grpo"
      NUM_GENERATIONS="4"
      NUM_BATCHES="1869"
      BETA="0.08"
      LEARNING_RATE="1e-6"
      ;;
    grpo-k4-lr5e-6)
      ADVANTAGE_ESTIMATOR="grpo"
      NUM_GENERATIONS="4"
      NUM_BATCHES="1869"
      BETA="0.08"
      LEARNING_RATE="5e-6"
      ;;
    grpo-k8-lr1e-6)
      ADVANTAGE_ESTIMATOR="grpo"
      NUM_GENERATIONS="8"
      NUM_BATCHES="935"
      BETA="0.08"
      LEARNING_RATE="1e-6"
      ;;
    grpo-k8-lr5e-6)
      ADVANTAGE_ESTIMATOR="grpo"
      NUM_GENERATIONS="8"
      NUM_BATCHES="935"
      BETA="0.08"
      LEARNING_RATE="5e-6"
      ;;
    rloo-k8-normalized)
      ADVANTAGE_ESTIMATOR="rloo"
      NUM_GENERATIONS="8"
      NUM_BATCHES="935"
      BETA="0.08"
      SAVE_INTERVAL_STEPS="200"
      MAX_TO_KEEP="8"
      ;;
    rloo-k4-seed1)
      ADVANTAGE_ESTIMATOR="rloo"
      NUM_GENERATIONS="4"
      NUM_BATCHES="1869"
      BETA="0.08"
      SHUFFLE_SEED="1"
      ;;
    rloo-k8-seed1)
      ADVANTAGE_ESTIMATOR="rloo"
      NUM_GENERATIONS="8"
      NUM_BATCHES="935"
      BETA="0.08"
      SHUFFLE_SEED="1"
      SAVE_INTERVAL_STEPS="200"
      MAX_TO_KEEP="8"
      ;;
    rloo-k8-beta-004)
      ADVANTAGE_ESTIMATOR="rloo"
      NUM_GENERATIONS="8"
      NUM_BATCHES="935"
      BETA="0.04"
      SAVE_INTERVAL_STEPS="200"
      MAX_TO_KEEP="8"
      ;;
    rloo-k8-beta-012)
      ADVANTAGE_ESTIMATOR="rloo"
      NUM_GENERATIONS="8"
      NUM_BATCHES="935"
      BETA="0.12"
      SAVE_INTERVAL_STEPS="200"
      MAX_TO_KEEP="8"
      ;;
    rloo-k4-beta-000)
      ADVANTAGE_ESTIMATOR="rloo"
      NUM_GENERATIONS="4"
      NUM_BATCHES="1869"
      BETA="0.0"
      ;;
    rloo-k4-beta-004)
      ADVANTAGE_ESTIMATOR="rloo"
      NUM_GENERATIONS="4"
      NUM_BATCHES="1869"
      BETA="0.04"
      ;;
    rloo-k4-beta-012)
      ADVANTAGE_ESTIMATOR="rloo"
      NUM_GENERATIONS="4"
      NUM_BATCHES="1869"
      BETA="0.12"
      ;;
    rloo-k4-beta005-lr1e-6)
      ADVANTAGE_ESTIMATOR="rloo"
      NUM_GENERATIONS="4"
      NUM_BATCHES="1869"
      BETA="0.05"
      LEARNING_RATE="1e-6"
      ;;
    rloo-k4-beta005-lr5e-6)
      ADVANTAGE_ESTIMATOR="rloo"
      NUM_GENERATIONS="4"
      NUM_BATCHES="1869"
      BETA="0.05"
      LEARNING_RATE="5e-6"
      ;;
    rloo-k8-beta005-lr1e-6)
      ADVANTAGE_ESTIMATOR="rloo"
      NUM_GENERATIONS="8"
      NUM_BATCHES="935"
      BETA="0.05"
      LEARNING_RATE="1e-6"
      SAVE_INTERVAL_STEPS="200"
      MAX_TO_KEEP="8"
      ;;
    rloo-k8-beta005-lr5e-6)
      ADVANTAGE_ESTIMATOR="rloo"
      NUM_GENERATIONS="8"
      NUM_BATCHES="935"
      BETA="0.05"
      LEARNING_RATE="5e-6"
      SAVE_INTERVAL_STEPS="200"
      MAX_TO_KEEP="8"
      ;;
    *)
      echo "Unknown experiment: $name" >&2
      return 1
      ;;
  esac

  WANDB_NAME="$name"
  CKPT_DIR="$QUEUE_ROOT/ckpts/$name"
  TENSORBOARD_DIR="$QUEUE_ROOT/tensorboard/$name"
  LOG="$QUEUE_ROOT/logs/$name.log"
}

latest_checkpoint_step() {
  local actor_dir="$1"
  if [[ ! -d "$actor_dir" ]]; then
    return 1
  fi
  find "$actor_dir" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" 2>/dev/null | sort -n | tail -n 1
}

evaluate_one() {
  local name="$1"
  local ckpt_actor_dir="$2"
  local eval_log="$QUEUE_ROOT/evals/$name.eval.log"
  local eval_result="$QUEUE_ROOT/evals/$name.result"
  local step

  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    step="0"
  else
    step=$(latest_checkpoint_step "$ckpt_actor_dir") || {
      echo "[$(date -Is)] No checkpoint found for $name at $ckpt_actor_dir"
      return 1
    }
  fi

  echo
  echo "============================================================"
  echo "[$(date -Is)] Evaluating $name"
  echo "  CKPT_DIR=$ckpt_actor_dir"
  echo "  STEP=$step"
  echo "  NUM_TEST_BATCHES=${QUEUE_EVAL_NUM_TEST_BATCHES}"
  echo "============================================================"

  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "[$(date -Is)] DRY_RUN=1; would evaluate $name now."
    echo "$name 0 1 0.00 $step" > "$eval_result"
    return 0
  fi

  (
    cd "$SCRIPT_DIR"
    env NUM_TEST_BATCHES="${QUEUE_EVAL_NUM_TEST_BATCHES}" DATA_SOURCE="kaggle" \
      "$PYTHON" -u evaluate.py \
        --preset greedy \
        --source kaggle \
        --ckpt-dir "$ckpt_actor_dir" \
        --step "$step"
  ) 2>&1 | tee "$eval_log"

  local final
  final=$(grep 'FINAL:' "$eval_log" | tail -n 1 || true)
  if [[ -z "$final" ]]; then
    echo "[$(date -Is)] Could not parse FINAL line for $name" >&2
    return 1
  fi

  local correct total acc
  correct=$(sed -n 's/.*correct=\([0-9][0-9]*\)\/\([0-9][0-9]*\).*/\1/p' <<< "$final")
  total=$(sed -n 's/.*correct=\([0-9][0-9]*\)\/\([0-9][0-9]*\).*/\2/p' <<< "$final")
  acc=$(sed -n 's/.*acc=\([0-9.][0-9.]*\)%.*/\1/p' <<< "$final")
  if [[ -z "$correct" || -z "$total" || -z "$acc" ]]; then
    echo "[$(date -Is)] Could not parse accuracy fields for $name: $final" >&2
    return 1
  fi

  echo "$name $correct $total $acc $step" > "$eval_result"
  echo "[$(date -Is)] Parsed $name: correct=$correct/$total acc=$acc step=$step"
}

run_auto_followup() {
  echo
  echo "============================================================"
  echo "[$(date -Is)] Evaluating normalized candidates and choosing sweep target"
  echo "============================================================"

  local candidate_results=()
  rm -f \
    "$QUEUE_ROOT/evals/grpo-k4.result" \
    "$QUEUE_ROOT/evals/grpo-k8.result" \
    "$QUEUE_ROOT/evals/rloo-k8-normalized.result" \
    "$QUEUE_ROOT/evals/rloo-k4-existing.result" \
    "$QUEUE_ROOT/evals/rloo-k4-beta-005-existing.result"

  evaluate_one "grpo-k4" "$QUEUE_ROOT/ckpts/grpo-k4/actor"
  candidate_results+=("$QUEUE_ROOT/evals/grpo-k4.result")

  evaluate_one "grpo-k8" "$QUEUE_ROOT/ckpts/grpo-k8/actor"
  candidate_results+=("$QUEUE_ROOT/evals/grpo-k8.result")

  evaluate_one "rloo-k8-normalized" "$QUEUE_ROOT/ckpts/rloo-k8-normalized/actor"
  candidate_results+=("$QUEUE_ROOT/evals/rloo-k8-normalized.result")

  local rloo_k4_ckpt_dir="${RLOO_K4_CKPT_DIR:-}"
  if [[ -z "$rloo_k4_ckpt_dir" && -d "$DEFAULT_RLOO_K4_CKPT_DIR" ]]; then
    rloo_k4_ckpt_dir="$DEFAULT_RLOO_K4_CKPT_DIR"
  fi

  if [[ -n "$rloo_k4_ckpt_dir" ]]; then
    evaluate_one "rloo-k4-beta-005-existing" "$rloo_k4_ckpt_dir"
    candidate_results+=("$QUEUE_ROOT/evals/rloo-k4-beta-005-existing.result")
  else
    echo "[$(date -Is)] No existing RLOO K=4 checkpoint found; auto follow-up will choose from GRPO K=4, GRPO K=8, and RLOO K=8 normalized only."
  fi

  local best_name=""
  local best_correct=-1
  local best_total=1
  local result_file name correct total acc step
  for result_file in "${candidate_results[@]}"; do
    [[ -f "$result_file" ]] || continue
    read -r name correct total acc step < "$result_file"
    if (( correct * best_total > best_correct * total )); then
      best_name="$name"
      best_correct="$correct"
      best_total="$total"
    fi
  done

  if [[ -z "$best_name" ]]; then
    echo "[$(date -Is)] No matrix candidate was evaluated, so no automatic follow-up can be chosen." >&2
    return 1
  fi

  echo "[$(date -Is)] Best matrix candidate: $best_name ($best_correct/$best_total)"
  if [[ "${AUTO_EVAL_ONLY:-0}" == "1" ]]; then
    echo "[$(date -Is)] AUTO_EVAL_ONLY=1; stopping after candidate comparison."
    return 0
  fi

  case "$best_name" in
    grpo-k4)
      read -r -a followups <<< "$(select_experiments grpo-k4-followup)"
      ;;
    grpo-k8)
      read -r -a followups <<< "$(select_experiments grpo-k8-followup)"
      ;;
    rloo-k8-normalized)
      read -r -a followups <<< "$(select_experiments rloo-k8-followup)"
      ;;
    rloo-k4-beta-005-existing)
      read -r -a followups <<< "$(select_experiments rloo-k4-followup)"
      ;;
    *)
      echo "[$(date -Is)] No follow-up profile for winner $best_name" >&2
      return 1
      ;;
  esac

  echo "[$(date -Is)] Running follow-up queue: ${followups[*]}"
  for experiment in "${followups[@]}"; do
    run_one "$experiment"
  done
}

run_one() {
  local name="$1"
  configure_experiment "$name"

  local done_file="$QUEUE_ROOT/status/$name.done"
  local failed_file="$QUEUE_ROOT/status/$name.failed"
  if [[ "${SKIP_DONE:-1}" == "1" && -f "$done_file" ]]; then
    echo "[$(date -Is)] Skipping $name; done marker exists at $done_file"
    return 0
  fi

  rm -f "$failed_file"
  mkdir -p "$CKPT_DIR" "$TENSORBOARD_DIR"

  echo
  echo "============================================================"
  echo "[$(date -Is)] Starting $name"
  echo "  ADVANTAGE_ESTIMATOR=$ADVANTAGE_ESTIMATOR"
  echo "  NUM_GENERATIONS=$NUM_GENERATIONS"
  echo "  NUM_BATCHES=$NUM_BATCHES"
  echo "  BETA=$BETA"
  echo "  EPSILON=$EPSILON"
  echo "  LEARNING_RATE=$LEARNING_RATE"
  echo "  SHUFFLE_SEED=$SHUFFLE_SEED"
  echo "  SAVE_INTERVAL_STEPS=$SAVE_INTERVAL_STEPS"
  echo "  MAX_TO_KEEP=$MAX_TO_KEEP"
  echo "  CKPT_DIR=$CKPT_DIR"
  echo "  TENSORBOARD_DIR=$TENSORBOARD_DIR"
  echo "  LOG=$LOG"
  echo "============================================================"

  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "[$(date -Is)] DRY_RUN=1; would run $name now."
    return 0
  fi

  (
    cd "$SCRIPT_DIR"
    env \
      DATA_SOURCE="$DATA_SOURCE" \
      ADVANTAGE_ESTIMATOR="$ADVANTAGE_ESTIMATOR" \
      NUM_GENERATIONS="$NUM_GENERATIONS" \
      NUM_BATCHES="$NUM_BATCHES" \
      BETA="$BETA" \
      EPSILON="$EPSILON" \
      LEARNING_RATE="$LEARNING_RATE" \
      TEMPERATURE="$TEMPERATURE" \
      TOP_P="$TOP_P" \
      TOP_K="$TOP_K" \
      SHUFFLE_SEED="$SHUFFLE_SEED" \
      NUM_TEST_BATCHES="$NUM_TEST_BATCHES" \
      LENGTH_PENALTY_WEIGHT="$LENGTH_PENALTY_WEIGHT" \
      LENGTH_PENALTY_TARGET_WORDS="$LENGTH_PENALTY_TARGET_WORDS" \
      LENGTH_PENALTY_MAX="$LENGTH_PENALTY_MAX" \
      SAVE_INTERVAL_STEPS="$SAVE_INTERVAL_STEPS" \
      MAX_TO_KEEP="$MAX_TO_KEEP" \
      CKPT_DIR="$CKPT_DIR" \
      TENSORBOARD_DIR="$TENSORBOARD_DIR" \
      WANDB_NAME="$WANDB_NAME" \
      "$PYTHON" -u train.py --source "$DATA_SOURCE"
  ) 2>&1 | tee -a "$LOG"

  local status=${PIPESTATUS[0]}
  if [[ $status -ne 0 ]]; then
    echo "[$(date -Is)] $name failed with status $status" | tee -a "$LOG"
    touch "$failed_file"
    return "$status"
  fi

  touch "$done_file"
  echo "[$(date -Is)] Finished $name" | tee -a "$LOG"
}

activate_env

echo "Queue root: $QUEUE_ROOT"
echo "Experiments: ${EXPERIMENTS[*]}"
for experiment in "${EXPERIMENTS[@]}"; do
  run_one "$experiment"
done

if [[ "${AUTO_FOLLOWUP:-0}" == "1" ]]; then
  run_auto_followup
fi

echo "[$(date -Is)] Experiment queue complete."
