"""Generate per-improvement training curve panels.

One clean line per run, no double-trace, baseline in every reward panel.
x-axis = raw GRPO step (runs end when they end).
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "analysis" / "wandb_csvs"
OUT = ROOT / "report" / "improvement_panels.png"


def read_run(tag: str) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(
        (CSV_DIR / f"wandb_{tag}.csv").open(newline="", encoding="utf-8")
    ))
    steps  = np.array([float(r["_step"])               for r in rows])
    reward = np.array([float(r["rewards/train/mean"])   for r in rows])
    kl     = np.array([float(r["actor/train/kl"])       for r in rows])
    return {"steps": steps, "reward": reward, "kl": kl}


def line(ax, tag, label, color, ls="-", lw=1.5, key="reward", sigma=1.3):
    d = read_run(tag)
    ax.plot(d["steps"], d[key], color=color, linestyle=ls, linewidth=0.5, alpha=0.18)
    ax.plot(d["steps"], gaussian_filter1d(d[key], sigma=sigma),
            color=color, linestyle=ls, linewidth=lw, label=label)


def finish(ax, title, ylabel, xlim, ylim):
    ax.set_title(title, fontsize=10.5, pad=6)
    ax.set_xlabel("Training step", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axhline(0, color="#cccccc", linewidth=0.7, zorder=0)
    ax.grid(color="#ebebeb", linewidth=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8.5)
    ax.legend(frameon=False, fontsize=8, loc="lower left", handlelength=1.6)


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=220)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.14, wspace=0.36)

    # matplotlib tab10 — the de-facto standard in scientific figures
    C = dict(
        baseline = "#cccccc",   # light gray
        k4       = "#ff7f0e",   # orange
        k8       = "#1f77b4",   # blue
        rloo_k8  = "#2ca02c",   # green
        rloo_k2  = "#d62728",   # red
        beta_lo  = "#9467bd",   # purple (β=.04, loosest)
        beta_mid = "#1f77b4",   # blue   (β=.08, default = k8)
        beta_hi  = "#17becf",   # cyan   (β=.12, tightest)
    )

    # ── (a) Group size ─────────────────────────────────────────────────────────
    ax = axes[0]
    line(ax, "baseline_k2", "GRPO  K=2 (baseline)", C["baseline"], lw=1.8)
    line(ax, "grpo_k4",     "GRPO  K=4",            C["k4"])
    line(ax, "grpo_k8",     "GRPO  K=8",            C["k8"])
    finish(ax, "(a) Group size", "Training mean reward", (0, 3400), (-0.5, 2.3))

    # ── (b) Estimator ─────────────────────────────────────────────────────────
    ax = axes[1]
    line(ax, "baseline_k2",        "GRPO  K=2 (baseline)",  C["baseline"], lw=1.8)
    line(ax, "grpo_k8",            "GRPO  K=8",             C["k8"])
    line(ax, "rloo_k8_normalized", "RLOO  K=8",             C["rloo_k8"])
    line(ax, "rloo_k2",            "RLOO  K=2 (collapsed)", C["rloo_k2"], ls="--")
    finish(ax, "(b) Estimator choice", "", (0, 3400), (-0.7, 2.3))

    # ── (c) KL penalty β — show KL not reward to see β effect ─────────────────
    ax = axes[2]
    line(ax, "grpo_k8_beta_012", r"$\beta=.12$",            C["beta_hi"],  key="kl")
    line(ax, "grpo_k8",          r"$\beta=.08$  (default)", C["beta_mid"], key="kl")
    line(ax, "grpo_k8_beta_004", r"$\beta=.04$",            C["beta_lo"],  key="kl")
    finish(ax, r"(c) KL penalty $\beta$  (K=8)",
           r"Train $\mathrm{KL}(\pi_\theta\|\pi_\mathrm{ref})$",
           (0, 900), (-0.02, 0.65))
    axes[2].legend(frameon=False, fontsize=8, loc="upper left", handlelength=1.6)

    fig.savefig(OUT, bbox_inches="tight", dpi=220)
    print(f"Saved → {OUT}")


if __name__ == "__main__":
    main()
