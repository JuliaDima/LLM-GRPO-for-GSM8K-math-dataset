#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=/home/ext_iuliaelisa15_gmail_com/LLM-GRPO-for-GSM8K-math-dataset/tpu-2026-main/scripts
VENV=/home/ext_iuliaelisa15_gmail_com/venvs/tunix
QUEUE_ROOT=/home/ext_iuliaelisa15_gmail_com/tpu-2026-runs
PYTHON=${PYTHON:-python}

cd "$SCRIPT_DIR"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
mkdir -p "$QUEUE_ROOT/evals"

for name in   grpo-k8-beta-004   grpo-k8-beta-004-seed1   grpo-k8-beta-004-seed2   grpo-k8-beta-004-seed3
 do
  actor_dir="$QUEUE_ROOT/ckpts/$name/actor"
  eval_log="$QUEUE_ROOT/evals/$name.eval.log"
  eval_result="$QUEUE_ROOT/evals/$name.result"

  if [[ ! -d "$actor_dir" ]]; then
    echo "[$(date -Is)] Missing checkpoint directory for $name: $actor_dir" >&2
    exit 1
  fi

  step=$(find "$actor_dir" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort -n | tail -n 1)
  if [[ -z "$step" ]]; then
    echo "[$(date -Is)] No checkpoint step found for $name under $actor_dir" >&2
    exit 1
  fi

  echo
  echo "============================================================"
  echo "[$(date -Is)] Evaluating $name"
  echo "  CKPT_DIR=$actor_dir"
  echo "  STEP=$step"
  echo "  NUM_TEST_BATCHES=1319"
  echo "============================================================"

  env NUM_TEST_BATCHES=1319 DATA_SOURCE=kaggle     "$PYTHON" -u evaluate.py       --preset greedy       --source kaggle       --ckpt-dir "$actor_dir"       --step "$step"     2>&1 | tee "$eval_log"

  final=$(grep "FINAL:" "$eval_log" | tail -n 1 || true)
  if [[ -z "$final" ]]; then
    echo "[$(date -Is)] Could not parse FINAL line for $name" >&2
    exit 1
  fi

  correct=$(sed -n "s/.*correct=\([0-9][0-9]*\)\/\([0-9][0-9]*\).*/\1/p" <<< "$final")
  total=$(sed -n "s/.*correct=\([0-9][0-9]*\)\/\([0-9][0-9]*\).*/\2/p" <<< "$final")
  acc=$(sed -n "s/.*acc=\([0-9.][0-9.]*\)%.*/\1/p" <<< "$final")
  partial=$(sed -n "s/.*partial=\([0-9.][0-9.]*\)%.*/\1/p" <<< "$final")
  format=$(sed -n "s/.*format=\([0-9.][0-9.]*\)%.*/\1/p" <<< "$final")

  echo "$name $correct $total $acc $partial $format $step" > "$eval_result"
  echo "[$(date -Is)] Parsed $name: correct=$correct/$total acc=$acc partial=$partial format=$format step=$step"
done

echo "[$(date -Is)] GRPO K=8 beta 0.04 seed eval complete."
