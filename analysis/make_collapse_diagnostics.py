"""Collapse diagnostics: 4-panel component reward breakdown across runs."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "analysis" / "wandb_csvs"
OUT = ROOT / "report" / "collapse_diagnostics.png"

SIGMA = 2.0

RUNS = [
    ("baseline_k2",  "GRPO K=2 (baseline)",  "#cccccc", "-",  1.8),
    ("rloo_k2",      "RLOO K=2 (collapsed)", "#d62728", "--", 1.5),
    ("grpo_k8",      "GRPO K=8",             "#1f77b4", "-",  1.5),
]

PANELS = [
    ("rewards/train/check_answer",           "(a) Answer correctness",   "Reward component", (-1.5, 3.2)),
    ("rewards/train/match_format_exactly",    "(b) Exact format match",   "",                 (-0.5, 3.2)),
    ("rewards/train/match_format_approximately", "(c) Approx. format match", "Reward component", (-3.0, 3.0)),
    ("completions/train/mean_length",         "(d) Mean response length", "",                 (-20,  780)),
]


def read_run(tag: str) -> dict[str, np.ndarray]:
    src = CSV_DIR / f"wandb_{tag}_full.csv"
    rows = [r for r in csv.DictReader(src.open(newline="")) if r["_step"]]
    def col(k):
        return np.array([float(r[k]) if r.get(k) else np.nan for r in rows])
    return {k: col(k) for k in
            ["_step", "rewards/train/check_answer", "rewards/train/match_format_exactly",
             "rewards/train/match_format_approximately", "completions/train/mean_length"]}


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    data = {tag: read_run(tag) for tag, *_ in RUNS}

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.5), dpi=220)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.10, hspace=0.48, wspace=0.32)
    axes_flat = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]

    for ax, (key, title, ylabel, ylim) in zip(axes_flat, PANELS):
        for tag, label, color, ls, lw in RUNS:
            d = data[tag]
            steps = d["_step"]
            raw = np.nan_to_num(d[key])
            ax.plot(steps, raw, color=color, linestyle=ls, linewidth=0.5, alpha=0.18)
            y = gaussian_filter1d(raw, sigma=SIGMA)
            ax.plot(steps, y, color=color, linestyle=ls, linewidth=lw, label=label)
        ax.set_title(title, fontsize=10.5, pad=5)
        ax.set_xlabel("Training step", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlim(0, 3400)
        ax.set_ylim(*ylim)
        ax.axhline(0, color="#cccccc", linewidth=0.7, zorder=0)
        ax.grid(color="#ebebeb", linewidth=0.6, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8.5)

    axes_flat[0].legend(frameon=False, fontsize=8, loc="upper right", handlelength=1.6)

    fig.savefig(OUT, bbox_inches="tight", dpi=220)
    print(f"Saved → {OUT}")


if __name__ == "__main__":
    main()
