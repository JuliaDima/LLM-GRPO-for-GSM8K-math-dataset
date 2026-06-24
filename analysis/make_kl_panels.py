"""KL divergence panels — mirrors improvement_panels.py but y=KL for (a)/(b), y=reward for (c)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "analysis" / "wandb_csvs"
OUT = ROOT / "report" / "kl_panels.png"

SIGMA = 1.5


def read_run(tag: str) -> dict[str, np.ndarray]:
    src = CSV_DIR / f"wandb_{tag}_full.csv"
    rows = [r for r in csv.DictReader(src.open(newline="")) if r["_step"]]
    def col(k):
        return np.array([float(r[k]) if r.get(k) else np.nan for r in rows])
    return {
        "steps":  col("_step"),
        "kl":     col("actor/train/kl"),
        "reward": col("rewards/train/mean"),
    }


def line(ax, tag, label, color, ls="-", lw=1.5, key="kl", sigma=SIGMA):
    d = read_run(tag)
    raw = np.nan_to_num(d[key])
    ax.plot(d["steps"], raw, color=color, linestyle=ls, linewidth=0.5, alpha=0.18)
    ax.plot(d["steps"], gaussian_filter1d(raw, sigma=sigma),
            color=color, linestyle=ls, linewidth=lw, label=label)


def finish(ax, title, ylabel, xlim, ylim, legend_loc="upper left"):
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
    ax.legend(frameon=False, fontsize=8, loc=legend_loc, handlelength=1.6)


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=220)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.14, wspace=0.38)

    C = dict(
        baseline = "#cccccc",
        k4       = "#ff7f0e",
        k8       = "#1f77b4",
        rloo_k8  = "#2ca02c",
        rloo_k2  = "#d62728",
        beta_lo  = "#9467bd",
        beta_mid = "#1f77b4",
        beta_hi  = "#17becf",
    )

    # ── (a) Group size — KL ────────────────────────────────────────────────────
    ax = axes[0]
    line(ax, "baseline_k2", "GRPO  K=2 (baseline)", C["baseline"], lw=1.8)
    line(ax, "grpo_k4",     "GRPO  K=4",            C["k4"])
    line(ax, "grpo_k8",     "GRPO  K=8",            C["k8"])
    finish(ax, "(a) Group size", r"Train $\mathrm{KL}(\pi_\theta\|\pi_\mathrm{ref})$",
           (0, 3400), (-0.05, 4.2))

    # ── (b) Estimator — KL (RLOO K=2 spike) ───────────────────────────────────
    ax = axes[1]
    line(ax, "baseline_k2",        "GRPO  K=2 (baseline)",  C["baseline"], lw=1.8)
    line(ax, "grpo_k8",            "GRPO  K=8",             C["k8"])
    line(ax, "rloo_k8_normalized", "RLOO  K=8",             C["rloo_k8"])
    line(ax, "rloo_k2",            "RLOO  K=2 (collapsed)", C["rloo_k2"], ls="--")
    finish(ax, "(b) Estimator choice", "",
           (0, 3400), (-0.2, 15.5), legend_loc="upper right")
    ax.axhline(14.507, color=C["rloo_k2"], linewidth=0.5, linestyle=":", alpha=0.5)

    # ── (c) β sweep — reward (showing accuracy payoff) ─────────────────────────
    ax = axes[2]
    line(ax, "grpo_k8_beta_012", r"$\beta=.12$",            C["beta_hi"],  key="reward")
    line(ax, "grpo_k8",          r"$\beta=.08$  (default)", C["beta_mid"], key="reward")
    line(ax, "grpo_k8_beta_004", r"$\beta=.04$",            C["beta_lo"],  key="reward")
    finish(ax, r"(c) KL penalty $\beta$  (K=8)",
           "Training mean reward",
           (0, 900), (-0.5, 2.5), legend_loc="lower right")

    fig.savefig(OUT, bbox_inches="tight", dpi=220)
    print(f"Saved → {OUT}")


if __name__ == "__main__":
    main()
