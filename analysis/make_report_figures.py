"""Generate the compact practical-section evidence figure from committed data."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "analysis" / "wandb_csvs"
SUMMARY = ROOT / "analysis" / "report_run_summary.csv"
OUT = ROOT / "report" / "controlled_comparison.png"

RUNS = {
    "baseline_k2": ("Baseline GRPO, K=2", 2, "#9c2f2f", "-"),
    "grpo_k4": ("GRPO, K=4", 4, "#d9822b", "-"),
    "grpo_k8": ("GRPO, K=8", 8, "#2878b5", "-"),
    "rloo_k8_normalized": ("RLOO, K=8", 8, "#4a9b73", "--"),
    "grpo_k8_beta_004": (r"GRPO, K=8, $\beta=.04$", 8, "#6f4c9b", "-"),
    "grpo_k8_beta_012": (r"GRPO, K=8, $\beta=.12$", 8, "#7f7f7f", ":"),
}

# The beta=.12 endpoint remains in panel (c) and Table 2; omitting its
# trajectory avoids a redundant sixth line in the history panels.
HISTORY_TAGS = [
    "baseline_k2",
    "grpo_k4",
    "grpo_k8",
    "rloo_k8_normalized",
    "grpo_k8_beta_004",
]


def read_history(tag: str) -> dict[str, np.ndarray]:
    path = CSV_DIR / f"wandb_{tag}.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    group_size = RUNS[tag][1] if tag in RUNS else 8
    return {
        "budget": np.array([float(row["_step"]) * group_size for row in rows]) / 1000,
        "reward": np.array([float(row["rewards/train/mean"]) for row in rows]),
        "kl": np.array([float(row["actor/train/kl"]) for row in rows]),
    }


def read_summary() -> dict[str, dict[str, str]]:
    with SUMMARY.open(newline="", encoding="utf-8") as handle:
        return {row["run"]: row for row in csv.DictReader(handle)}


def main() -> None:
    histories = {tag: read_history(tag) for tag in RUNS}
    summary = read_summary()

    plt.rcParams.update({
        "font.size": 11.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
    })
    fig = plt.figure(figsize=(10.8, 6.4), dpi=220)
    grid = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.55)
    axes = [
        fig.add_subplot(grid[0, 0:2]),
        fig.add_subplot(grid[0, 2:4]),
        fig.add_subplot(grid[1, 1:3]),
    ]

    for tag in HISTORY_TAGS:
        label, _, color, style = RUNS[tag]
        hist = histories[tag]
        axes[0].plot(hist["budget"], hist["reward"], style, color=color,
                     marker="o", markersize=2, linewidth=1, label=label)
        axes[1].plot(hist["budget"], hist["kl"], style, color=color,
                     linewidth=1, alpha=0.9, label=label)

    axes[0].set(title="(a) Mean rollout reward", xlabel="Sampled completions (thousands)", ylabel="Reward")
    axes[1].set(title=r"(b) $\mathrm{KL}(\pi_\theta\|\pi_{ref})$", xlabel="Sampled completions (thousands)", ylabel="Train KL")
    for ax in axes[:2]:
        ax.set_xlim(0, 6.9)
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False, ncol=2, loc="lower left")

    diagnostic_tags = [
        "baseline_k2", "grpo_k4", "grpo_k8", "rloo_k8_normalized",
        "grpo_k8_beta_004", "grpo_k8_beta_012",
        "grpo_k8_beta_004_seed1", "grpo_k8_beta_004_seed2",
        "grpo_k8_beta_004_seed3",
    ]
    seed_colors = {"grpo_k8_beta_004_seed1": "#6f4c9b", "grpo_k8_beta_004_seed2": "#6f4c9b", "grpo_k8_beta_004_seed3": "#6f4c9b"}
    for tag in diagnostic_tags:
        history_tag = tag
        if tag.startswith("grpo_k8_beta_004_seed"):
            history_tag = tag
        hist = read_history(history_tag)
        kl_tail = float(np.mean(hist["kl"][-3:]))
        acc = float(summary[tag]["accuracy_pct"])
        color = seed_colors[tag] if tag in seed_colors else RUNS[tag][2]
        marker = "D" if "seed" in tag or tag == "grpo_k8_beta_004" else "o"
        axes[2].scatter(kl_tail, acc, s=34, color=color, marker=marker,
                        edgecolor="white", linewidth=0.4, zorder=3)

    label_tags = [
        "baseline_k2", "grpo_k4", "grpo_k8", "rloo_k8_normalized",
        "grpo_k8_beta_004", "grpo_k8_beta_012",
    ]
    labels = {
        "baseline_k2": "K2 baseline",
        "grpo_k4": "G-K4",
        "grpo_k8": "G-K8",
        "rloo_k8_normalized": "R-K8",
        "grpo_k8_beta_004": r"$\beta=.04$ seeds",
        "grpo_k8_beta_012": r"$\beta=.12$",
    }
    offsets = {
        "baseline_k2": (-20, 5), "grpo_k4": (8, -12), "grpo_k8": (8, 5),
        "rloo_k8_normalized": (8, -14), "grpo_k8_beta_004": (8, 16),
        "grpo_k8_beta_012": (-45, -20),
    }
    for tag in label_tags:
        hist = read_history(tag)
        x = float(np.mean(hist["kl"][-3:]))
        y = float(summary[tag]["accuracy_pct"])
        axes[2].annotate(labels[tag], (x, y), xytext=offsets[tag],
                         textcoords="offset points", fontsize=8.5)
    axes[2].set(title="(c) Similar KL, different accuracy", xlabel="Mean KL, final 3 logs", ylabel="Full-test accuracy (%)")
    axes[2].set_xscale("log")
    axes[2].set_xlim(0.025, 1.8)
    axes[2].set_ylim(3, 70)
    axes[2].grid(alpha=0.2)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.96, bottom=0.09)
    fig.savefig(OUT, bbox_inches="tight")


if __name__ == "__main__":
    main()
