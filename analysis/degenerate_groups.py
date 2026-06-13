"""Measure degenerate reward groups from exported W&B CSVs.

A degenerate group has rewards/train/min == rewards/train/max, giving zero
within-group reward variance and therefore no relative advantage signal.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WANDB_DIR = ROOT / "analysis" / "wandb_csvs"
DEFAULT_OUT = ROOT / "analysis" / "degenerate_groups.csv"
DEFAULT_BINS_OUT = ROOT / "analysis" / "degenerate_groups_binned.csv"
TOL = 1e-9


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


def experiment_k(experiment: str) -> str:
    config = ROOT / "experiments" / experiment / "config.env"
    if not config.exists():
        return ""
    return parse_env(config).get("NUM_GENERATIONS", "")


def binned(values: list[int], n_bins: int) -> list[tuple[int, float, float | str]]:
    out = []
    n = len(values)
    for idx in range(n_bins):
        lo, hi = idx * n // n_bins, (idx + 1) * n // n_bins
        segment = values[lo:hi]
        frac = round(sum(segment) / len(segment), 4) if segment else ""
        out.append((idx, round((idx + 0.5) / n_bins, 3), frac))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wandb-dir", type=Path, default=DEFAULT_WANDB_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--bins-out", type=Path, default=DEFAULT_BINS_OUT)
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()

    files = sorted(args.wandb_dir.glob("wandb_*.csv"))
    if not files:
        raise SystemExit(f"No wandb_*.csv files found under {args.wandb_dir}")

    overall_rows = []
    binned_rows = []
    for path in files:
        experiment = path.stem.removeprefix("wandb_")
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        degen = []
        for row in rows:
            mn, mx = row.get("rewards/train/min"), row.get("rewards/train/max")
            if mn in (None, "") or mx in (None, ""):
                continue
            degen.append(1 if abs(float(mx) - float(mn)) < TOL else 0)

        frac = sum(degen) / len(degen) if degen else float("nan")
        overall_rows.append({
            "experiment": experiment,
            "K": experiment_k(experiment),
            "n_steps": len(degen),
            "degenerate_fraction": round(frac, 4),
        })
        for bin_idx, progress, bin_frac in binned(degen, args.bins):
            binned_rows.append({
                "experiment": experiment,
                "K": experiment_k(experiment),
                "bin": bin_idx,
                "progress": progress,
                "degenerate_fraction": bin_frac,
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(overall_rows[0].keys()))
        writer.writeheader()
        writer.writerows(overall_rows)

    with args.bins_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(binned_rows[0].keys()))
        writer.writeheader()
        writer.writerows(binned_rows)

    print(f"wrote {args.out}")
    print(f"wrote {args.bins_out}")


if __name__ == "__main__":
    main()
