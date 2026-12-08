"""Render example observations from both scenarios for the report (report/figures/scenarios.png).

Top row: raw 320x240 frames; bottom row: the 128x128 network input after resizing.
Run from the repo root: python scripts/make_scenario_figure.py
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.envs import VizDoomEnv  # noqa: E402


def grab(scenario: str, n_steps: int, seed: int = 3):
    env = VizDoomEnv(scenario, frame_stack=1, seed=seed)
    env.reset()
    rng = np.random.default_rng(seed)
    forward = 3 if scenario == "deadly_corridor" else 2  # MOVE_FORWARD index
    for _ in range(n_steps):
        a = forward if rng.random() < 0.7 else int(rng.integers(env.n_actions))
        _, _, done, _ = env.step(a)
        if done:
            env.reset()
    raw = env.get_render_frame()
    small = np.transpose(env._frame(allow_flicker=False), (1, 2, 0))
    env.close()
    return raw, small


def main() -> None:
    out = os.path.join("report", "figures", "scenarios.png")
    panels = [("deadly_corridor", 6), ("my_way_home", 15)]
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.9))
    for col, (sc, steps) in enumerate(panels):
        raw, small = grab(sc, steps)
        axes[0, col].imshow(raw)
        axes[0, col].set_title(sc, fontsize=8)
        axes[1, col].imshow(small)
    axes[0, 0].set_ylabel("raw 320x240", fontsize=7)
    axes[1, 0].set_ylabel("input 128x128", fontsize=7)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(pad=0.3)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
