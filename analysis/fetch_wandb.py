"""Export W&B scalar histories for registered experiments.

The script reads experiment names from experiments/*/config.env by default.
Each config's WANDB_NAME is treated as the W&B display name, and the local
experiment folder name is used as the output tag.

Examples:
    python analysis/fetch_wandb.py --project ENTITY/PROJECT
    python analysis/fetch_wandb.py --project ENTITY/PROJECT \
        --run rloo_k4_compute_normalized=actual_wandb_name
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import wandb


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
DEFAULT_OUT_DIR = ROOT / "analysis" / "wandb_csvs"

KEYS = [
    "_step",
    "rewards/train/sum",
    "rewards/train/mean",
    "rewards/train/min",
    "rewards/train/max",
    "actor/train/kl",
    "completions/train/mean_length",
    "completions/eval/mean_length",
]


def parse_env(path: Path) -> dict[str, str]:
    values = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if sep:
            values[key] = value
    return values


def registered_runs() -> dict[str, str]:
    runs = {}
    for config_path in sorted(EXPERIMENTS.glob("*/config.env")):
        values = parse_env(config_path)
        wandb_name = values.get("WANDB_NAME")
        if wandb_name:
            runs[config_path.parent.name] = wandb_name
    return runs


def parse_run_overrides(items: list[str]) -> dict[str, str]:
    overrides = {}
    for item in items:
        local_name, sep, wandb_name = item.partition("=")
        if not sep or not local_name or not wandb_name:
            raise SystemExit(f"Invalid --run value {item!r}; expected local=wandb_display_name")
        overrides[local_name] = wandb_name
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True, help="W&B project path, e.g. entity/project")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        help="Override a display name: local_experiment=wandb_display_name",
    )
    args = parser.parse_args()

    runs = registered_runs()
    runs.update(parse_run_overrides(args.run))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    api = wandb.Api()
    found = {run.name: run for run in api.runs(args.project)}

    for local_name, wandb_name in runs.items():
        run = found.get(wandb_name)
        if run is None:
            print(f"missing: {local_name} -> {wandb_name!r}")
            continue

        rows = [{key: row.get(key) for key in KEYS} for row in run.scan_history(keys=KEYS)]
        out_path = args.out_dir / f"wandb_{local_name}.csv"
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=KEYS)
            writer.writeheader()
            writer.writerows(rows)

        last_kl = next((r["actor/train/kl"] for r in reversed(rows) if r["actor/train/kl"] is not None), None)
        last_len = next(
            (r["completions/eval/mean_length"] for r in reversed(rows)
             if r["completions/eval/mean_length"] is not None),
            None,
        )
        print(f"wrote {out_path} ({len(rows)} rows) last_kl={last_kl} last_eval_len={last_len}")


if __name__ == "__main__":
    main()
