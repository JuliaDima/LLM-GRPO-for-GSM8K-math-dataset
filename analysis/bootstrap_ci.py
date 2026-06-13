"""Bootstrap 95% CIs from committed per-prompt eval artifacts."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "analysis" / "accuracy_ci.md"


def load_correct(path: Path) -> list[int]:
    with path.open(encoding="utf-8") as f:
        return [int(row["correct"]) for row in csv.DictReader(f)]


def bootstrap_ci(values: list[int], n_boot: int, seed: int) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n * 100.0)
    means.sort()
    point = sum(values) / n * 100.0
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return point, lo, hi


def discover_per_prompt_files() -> list[Path]:
    return sorted((ROOT / "experiments").glob("*/eval_results/*_per_prompt.csv"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    files = discover_per_prompt_files()
    if not files:
        raise SystemExit("No experiments/*/eval_results/*_per_prompt.csv files found.")

    rows = []
    for path in files:
        values = load_correct(path)
        acc, lo, hi = bootstrap_ci(values, args.n_boot, args.seed)
        experiment = path.parents[1].name
        run_name = path.name.removesuffix("_per_prompt.csv")
        rows.append((experiment, run_name, sum(values), len(values), acc, lo, hi))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        f.write("# GSM8K Accuracy With Bootstrap 95% CI\n\n")
        f.write(
            f"Seed {args.seed}, {args.n_boot} bootstrap resamples over held-out prompts. "
            "Source: `experiments/*/eval_results/*_per_prompt.csv`.\n\n"
        )
        f.write("| Experiment | Eval artifact | Accuracy | 95% CI | Correct/total |\n")
        f.write("| --- | --- | ---: | ---: | ---: |\n")
        for experiment, run_name, n_correct, n_total, acc, lo, hi in rows:
            f.write(
                f"| {experiment} | `{run_name}` | {acc:.2f}% | "
                f"[{lo:.2f}%, {hi:.2f}%] | {n_correct}/{n_total} |\n"
            )

    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
