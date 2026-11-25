"""Generate IEEE-formatted report plots from results/*/train.csv & eval.json."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


AGENT_STYLE = {
    "stack4": {"label": "PPO + 4-Frame Stack", "color": "#1f77b4"},
    "lstm": {"label": "PPO + LSTM (1-Frame)", "color": "#d62728"},
}


def load_csv_series(csv_path: str, column: str) -> Tuple[np.ndarray, np.ndarray]:
    steps, vals = [], []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            v = float(row[column])
            if not np.isnan(v):
                steps.append(float(row["step"]))
                vals.append(v)
    return np.asarray(steps), np.asarray(vals)


def aggregate_seeds(
    seed_csvs: List[str], column: str, n_grid: int = 200
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    series = [load_csv_series(p, column) for p in seed_csvs]
    series = [(s, v) for s, v in series if len(s) > 1]
    if not series:
        return np.array([]), np.array([]), np.array([])

    min_s = max(s[0] for s, _ in series)
    max_s = min(s[-1] for s, _ in series)
    grid = np.linspace(min_s, max_s, n_grid)
    interp = np.stack([np.interp(grid, s, v) for s, v in series], axis=0)
    return grid, interp.mean(axis=0), interp.std(axis=0)


def plot_scenario_curves(results_dir: str, scenario: str, out_dir: str) -> None:
    metrics = [
        ("mean_reward", "Episode Return"),
        ("success_rate", "Success Rate"),
        ("value_loss", "Critic Value Loss"),
        ("entropy", "Policy Entropy"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    any_data = False

    for ax, (col, ylabel) in zip(axes.flat, metrics):
        for agent, style in AGENT_STYLE.items():
            pattern = os.path.join(results_dir, scenario, agent, "seed_*", "train.csv")
            csvs = sorted(glob.glob(pattern))
            if not csvs:
                continue
            x, mean, std = aggregate_seeds(csvs, col)
            if len(x) == 0:
                continue
            any_data = True
            ax.plot(x / 1e6, mean, label=f"{style['label']} (n={len(csvs)})", color=style["color"], lw=1.6)
            if len(csvs) > 1:
                ax.fill_between(x / 1e6, mean - std, mean + std, color=style["color"], alpha=0.2)
        ax.set_xlabel("Environment Steps (millions)", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=7.5)

    if not any_data:
        plt.close(fig)
        return

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8.5)
    fig.suptitle(f"Training Curves — {scenario}", fontsize=10, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"curves_{scenario}.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")


def plot_eval_summary(results_dir: str, scenarios: List[str], out_dir: str) -> None:
    summary_rows: Dict[str, Dict[str, List[Dict]]] = {}
    for scen in scenarios:
        for agent in AGENT_STYLE:
            pattern = os.path.join(results_dir, scen, agent, "seed_*", "eval.json")
            files = sorted(glob.glob(pattern))
            if files:
                summary_rows.setdefault(scen, {})[agent] = [json.load(open(f)) for f in files]

    if not summary_rows:
        return

    fig, axes = plt.subplots(1, len(summary_rows), figsize=(3.6 * len(summary_rows), 2.8))
    if len(summary_rows) == 1:
        axes = [axes]

    for ax, (scen, agents_map) in zip(axes, summary_rows.items()):
        names, means, stds, colors = [], [], [], []
        for agent, style in AGENT_STYLE.items():
            if agent not in agents_map:
                continue
            vals = [d["mean_reward"] for d in agents_map[agent]]
            names.append(style["label"])
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals)))
            colors.append(style["color"])
        x = np.arange(len(names))
        ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.85, width=0.55)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=7.5)
        ax.set_title(scen, fontsize=9)
        ax.set_ylabel("30-Ep Eval Return", fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "eval_summary.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Generate IEEE report plots from results/.")
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument("--out-dir", type=str, default="report/figures")
    p.add_argument("--scenarios", nargs="+", default=["deadly_corridor", "my_way_home", "basic"])
    args = p.parse_args()

    for scen in args.scenarios:
        plot_scenario_curves(args.results_dir, scen, args.out_dir)
    plot_eval_summary(args.results_dir, args.scenarios, args.out_dir)


if __name__ == "__main__":
    main()
