"""Figures for the report, generated from results_v2/ (final hyperparameters).

  python -m src.plot_report

Writes report/figures/curves_v2.png (training success rate per condition) and
report/figures/eval_v2.png (evaluation success rate per seed and condition).
"""

from __future__ import annotations

import csv
import glob
import json
import os
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = "results_v2"
OUT = os.path.join("report", "figures")

# (scenario dir, run-name suffix, panel title)
CONDITIONS: List[Tuple[str, str, str]] = [
    ("deadly_corridor", "", "Corridor"),
    ("deadly_corridor", "_flicker50", "Corridor, flicker 0.5"),
    ("deadly_corridor", "_flicker75", "Corridor, flicker 0.75"),
    ("my_way_home", "", "Maze"),
]
# agent run name -> (label, colour, line style, marker)
AGENTS: Dict[str, Tuple[str, str, str, str]] = {
    "stack4": ("Stack4", "#257de0", "-", "o"),
    "lstm": ("LSTM", "#f47230", "--", "s"),
}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update(
    {
        "font.size": 7,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
    }
)


def load_curve(path: str, column: str) -> Tuple[np.ndarray, np.ndarray]:
    steps, vals = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            v = row[column]
            if v in ("", "nan"):
                continue
            steps.append(float(row["step"]))
            vals.append(float(v))
    return np.asarray(steps), np.asarray(vals)


def seed_paths(scenario: str, tag: str, fname: str) -> List[str]:
    return sorted(glob.glob(os.path.join(RESULTS, scenario, tag, "seed_*", fname)))


def plot_curves() -> None:
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.75), sharey=True)
    for ax, (scenario, suffix, title) in zip(axes, CONDITIONS):
        for agent, (label, colour, ls, _) in AGENTS.items():
            curves = [load_curve(p, "success_rate") for p in seed_paths(scenario, agent + suffix, "train.csv")]
            if not curves:
                continue
            grid = np.linspace(0, 2e6, 200)
            interp = np.stack([np.interp(grid, s, v) for s, v in curves])
            for row in interp:
                ax.plot(grid / 1e6, row, color=colour, lw=0.6, alpha=0.4, ls=ls)
            ax.plot(grid / 1e6, interp.mean(axis=0), color=colour, lw=1.6, ls=ls, label=label)
        ax.set_title(title, fontsize=7.5, color=INK)
        ax.set_xlabel("Agent steps (millions)")
        ax.set_xlim(0, 2)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Training success rate")
    axes[0].legend(frameon=False, loc="upper left", handlelength=2.6)
    fig.tight_layout(pad=0.4, w_pad=0.8)
    out = os.path.join(OUT, "curves_v2.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("saved", out)


def plot_eval() -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    width = 0.3
    for a_idx, (agent, (label, colour, _, marker)) in enumerate(AGENTS.items()):
        for c_idx, (scenario, suffix, _) in enumerate(CONDITIONS):
            evals = [json.load(open(p)) for p in seed_paths(scenario, agent + suffix, "eval.json")]
            succ = [e["success_rate"] for e in evals]
            x = c_idx + (a_idx - 0.5) * (width + 0.04)
            ax.bar(x, np.mean(succ), width=width, color=colour, label=label if c_idx == 0 else None, zorder=2)
            jitter = np.linspace(-0.08, 0.08, len(succ))
            ax.scatter(
                x + jitter, succ, s=14, marker=marker, facecolor="white", edgecolor=INK, linewidth=0.7, zorder=3
            )
    ax.set_xticks(range(len(CONDITIONS)))
    ax.set_xticklabels(["Corridor", "Corridor\nflicker 0.5", "Corridor\nflicker 0.75", "Maze"])
    ax.set_ylabel("Evaluation success rate")
    ax.set_ylim(-0.05, 1.08)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.42, 1.16))
    fig.tight_layout(pad=0.4)
    out = os.path.join(OUT, "eval_v2.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    plot_curves()
    plot_eval()
