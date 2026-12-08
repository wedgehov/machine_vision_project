"""Evaluate trained Stack4 / LSTM checkpoints over N episodes and export media."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.envs import VizDoomEnv
from src.models import LstmActorCritic, build_agent
from src.ppo import resolve_device


def save_frame_strip(frames: List[np.ndarray], out_path: str, title: str, n_cols: int = 6) -> None:
    """Save an evenly spaced horizontal strip of RGB frames for the LaTeX report."""
    if not frames:
        return
    idxs = np.linspace(0, len(frames) - 1, num=min(n_cols, len(frames)), dtype=int)
    fig, axes = plt.subplots(1, len(idxs), figsize=(2.2 * len(idxs), 2.1))
    if len(idxs) == 1:
        axes = [axes]
    for ax, idx in zip(axes, idxs):
        ax.imshow(frames[idx])
        ax.set_title(f"t={idx}", fontsize=8)
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def evaluate_checkpoint(
    checkpoint_path: str,
    episodes: int = 30,
    eval_seed: int = 10_000,
    deterministic: bool = False,
    flicker_prob: float | None = None,
    device_str: str = "auto",
    out_json: str | None = None,
    save_media: bool = False,
    media_dir: str | None = None,
) -> Dict[str, Any]:
    device = resolve_device(device_str)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    scenario = cfg["scenario"]
    agent_type = cfg["agent"]
    frame_stack = 4 if agent_type == "stack4" else 1
    img_size = cfg["img_size"]
    frame_skip = cfg["frame_skip"]
    f_prob = cfg.get("flicker_prob", 0.0) if flicker_prob is None else flicker_prob

    env = VizDoomEnv(
        scenario=scenario,
        frame_stack=frame_stack,
        img_size=img_size,
        frame_skip=frame_skip,
        seed=eval_seed,
        flicker_prob=f_prob,
    )

    agent = build_agent(
        agent_type=agent_type,
        in_channels=ckpt["in_channels"],
        n_actions=ckpt["n_actions"],
        img_size=img_size,
        hidden_dim=cfg["hidden_dim"],
        lstm_hidden_size=cfg.get("lstm_hidden_size", 256),
        forget_bias=cfg.get("forget_bias", 1.0),
        lstm_layout=cfg.get("lstm_layout", "pre_fc"),
    ).to(device)
    agent.load_state_dict(ckpt["model_state_dict"])
    agent.eval()

    is_lstm = isinstance(agent, LstmActorCritic)
    ep_records: List[Dict[str, Any]] = []
    best_frames: List[np.ndarray] = []
    worst_frames: List[np.ndarray] = []
    best_rew = float("-inf")
    worst_rew = float("inf")

    try:
        for ep_idx in range(episodes):
            obs = env.reset()
            done = False
            frames = [env.get_render_frame()] if save_media else []

            if is_lstm:
                state = agent.init_state(1, device)
                prev_done = torch.ones(1, dtype=torch.float32, device=device)

            ep_info: Dict[str, Any] = {}
            while not done:
                obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
                with torch.no_grad():
                    if is_lstm:
                        action, _, _, state = agent.act(
                            obs_t, state, prev_done, deterministic=deterministic
                        )
                        prev_done = torch.zeros(1, dtype=torch.float32, device=device)
                    else:
                        action, _, _ = agent.act(obs_t, deterministic=deterministic)

                obs, _, done, info = env.step(int(action.item()))
                if save_media and not done:
                    frames.append(env.get_render_frame())
                if "episode" in info:
                    ep_info = info["episode"]

            ep_records.append(ep_info)
            rew = ep_info["reward"]
            if save_media:
                if rew > best_rew:
                    best_rew = rew
                    best_frames = frames
                if rew < worst_rew:
                    worst_rew = rew
                    worst_frames = frames
    finally:
        env.close()

    rewards = np.array([r["reward"] for r in ep_records], dtype=float)
    raw_rewards = np.array([r["raw_reward"] for r in ep_records], dtype=float)
    lengths = np.array([r["length"] for r in ep_records], dtype=float)
    progress = np.array([r["progress"] for r in ep_records], dtype=float)
    kills = np.array([r["kills"] for r in ep_records], dtype=float)
    success = np.array([r["success"] for r in ep_records], dtype=float)

    summary = {
        "checkpoint": checkpoint_path,
        "scenario": scenario,
        "agent": agent_type,
        "seed": cfg["seed"],
        "episodes": episodes,
        "deterministic": deterministic,
        "flicker_prob": f_prob,
        "mean_reward": float(rewards.mean()),
        "median_reward": float(np.median(rewards)),
        "std_reward": float(rewards.std()),
        "min_reward": float(rewards.min()),
        "max_reward": float(rewards.max()),
        "mean_raw_reward": float(raw_rewards.mean()),
        "mean_length": float(lengths.mean()),
        "mean_progress": float(progress.mean()),
        "mean_kills": float(kills.mean()),
        "success_rate": float(success.mean()),
        "per_episode": ep_records,
    }

    tag = cfg.get("run_name") or agent_type
    if out_json is None:
        out_json = os.path.join(
            cfg.get("results_dir", "results"),
            scenario,
            tag,
            f"seed_{cfg['seed']}",
            "eval.json",
        )
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    if save_media:
        if media_dir is None:
            media_dir = os.path.dirname(checkpoint_path)
        os.makedirs(media_dir, exist_ok=True)
        if best_frames:
            imageio.mimsave(os.path.join(media_dir, "best_episode.gif"), best_frames, fps=15)
            save_frame_strip(
                best_frames,
                os.path.join(media_dir, "best_episode_strip.png"),
                f"{scenario} ({agent_type}) — Best Episode (return={best_rew:.2f})",
            )
        if worst_frames:
            imageio.mimsave(os.path.join(media_dir, "worst_episode.gif"), worst_frames, fps=15)
            save_frame_strip(
                worst_frames,
                os.path.join(media_dir, "worst_episode_strip.png"),
                f"{scenario} ({agent_type}) — Worst Episode (return={worst_rew:.2f})",
            )

    print(
        f"[eval] {scenario}/{tag}/seed_{cfg['seed']} ({episodes} eps): "
        f"mean={summary['mean_reward']:.2f} +/- {summary['std_reward']:.2f} | "
        f"median={summary['median_reward']:.2f} | succ={summary['success_rate']:.2f} | "
        f"len={summary['mean_length']:.1f} -> {out_json}"
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a trained VizDoom PPO checkpoint.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--eval-seed", type=int, default=10_000)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--flicker-prob", type=float, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out-json", type=str, default=None)
    p.add_argument("--save-media", action="store_true")
    p.add_argument("--media-dir", type=str, default=None)
    args = p.parse_args()

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        episodes=args.episodes,
        eval_seed=args.eval_seed,
        deterministic=args.deterministic,
        flicker_prob=args.flicker_prob,
        device_str=args.device,
        out_json=args.out_json,
        save_media=args.save_media,
        media_dir=args.media_dir,
    )


if __name__ == "__main__":
    main()
