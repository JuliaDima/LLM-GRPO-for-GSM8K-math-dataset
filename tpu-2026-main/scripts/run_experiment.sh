#!/usr/bin/env bash
# Launch a named experiment manifest through run_tmux.sh.
#
# Usage:
#   ./run_experiment.sh ../../experiments/rloo_k4_compute_normalized/config.env

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <experiment-config.env>"
  exit 2
fi

CONFIG_PATH="$1"
if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "experiment config not found: $CONFIG_PATH"
  exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EXPERIMENT_DIR=$(cd "$(dirname "$CONFIG_PATH")" && pwd)

set -a
source "$CONFIG_PATH"
set +a

if [[ -z "${WANDB_NAME:-}" ]]; then
  WANDB_NAME=$(basename "$EXPERIMENT_DIR")
  export WANDB_NAME
fi

exec "$SCRIPT_DIR/run_tmux.sh"
