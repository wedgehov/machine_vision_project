"""Shared PPO + Recurrent PPO (CleanRL-style) training engine.

Both ``stack4`` (4-frame CNN) and ``lstm`` (1-frame CNN + LSTM) run through the
exact same rollout loop, GAE calculation, optimizer, learning-rate/entropy
schedules, and logging pipeline. The only algorithmic difference is minibatch
formation: random transitions for ``stack4`` vs. contiguous sequence chunks with
stored initial hidden states and episode-boundary masking for ``lstm``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import csv
import json
import os
import random
import subprocess
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.envs import SCENARIO_SPECS, make_vec_env
from src.models import LstmActorCritic, StackActorCritic, build_agent, parameter_breakdown


@dataclass
class PPOConfig:
    scenario: str = "deadly_corridor"
    agent: str = "stack4"  # "stack4" or "lstm"
    seed: int = 0
    total_steps: int = 2_000_000
    n_actors: int = 32
    horizon: int = 256
    seq_len: int = 64
    epochs_per_update: int = 4
    batch_size: int = 512
    lr: float = 2.5e-4
    lr_floor: float = 0.3
    clip_eps: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    vf_coef: float = 0.5
    ent_coef_start: float = 0.02
    ent_coef_end: float = 0.005
    ent_decay_steps: int = 500_000
    max_grad_norm: float = 0.5
    img_size: int = 128
    hidden_dim: int = 256
    lstm_hidden_size: int = 256
    forget_bias: float = 1.0
    lstm_layout: str = "pre_fc"  # "pre_fc": CNN->FC->LSTM, "post_fc": CNN->LSTM->FC
    frame_skip: Optional[int] = None
    reward_scale: Optional[float] = None
    flicker_prob: float = 0.0
    sync_env: bool = False
    device: str = "auto"
    results_dir: str = "results"
    checkpoints_dir: str = "checkpoints"
    run_name: Optional[str] = None
    log_window: int = 100


def resolve_device(device_str: str) -> torch.device:
    if device_str != "auto":
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    next_done: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (CleanRL convention).

    Here ``dones[t] == 1`` means ``obs[t]`` is the FIRST observation of a new
    episode (i.e., step ``t - 1`` ended an episode). Therefore whether step
    ``t`` terminated is given by ``dones[t + 1]`` for ``t < T - 1`` and
    ``next_done`` for ``t == T - 1``.
    """
    horizon = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(next_value)

    for t in reversed(range(horizon)):
        if t == horizon - 1:
            next_nonterminal = 1.0 - next_done
            next_val = next_value
        else:
            next_nonterminal = 1.0 - dones[t + 1]
            next_val = values[t + 1]

        delta = rewards[t] + gamma * next_val * next_nonterminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


def _save_checkpoint(
    path: str,
    agent: nn.Module,
    cfg: PPOConfig,
    n_actions: int,
    in_channels: int,
    step_count: int,
    mean_reward: float,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model_state_dict": agent.state_dict(),
            "config": asdict(cfg),
            "n_actions": n_actions,
            "in_channels": in_channels,
            "step": step_count,
            "mean_reward": mean_reward,
        },
        path,
    )


def train_ppo(cfg: PPOConfig) -> Dict[str, Any]:
    """Run PPO or Recurrent PPO training and persist logs & checkpoints."""
    if cfg.scenario not in SCENARIO_SPECS:
        raise ValueError(f"Unknown scenario: {cfg.scenario}")
    if cfg.agent not in ("stack4", "lstm"):
        raise ValueError(f"Unknown agent: {cfg.agent}")
    if cfg.agent == "lstm" and cfg.horizon % cfg.seq_len != 0:
        raise ValueError(
            f"horizon ({cfg.horizon}) must be divisible by seq_len ({cfg.seq_len})."
        )

    spec = SCENARIO_SPECS[cfg.scenario]
    frame_stack = 4 if cfg.agent == "stack4" else 1
    frame_skip = cfg.frame_skip if cfg.frame_skip is not None else spec.frame_skip
    reward_scale = cfg.reward_scale if cfg.reward_scale is not None else spec.reward_scale

    # Store resolved values back onto config for faithful config.json logging
    cfg.frame_skip = frame_skip
    cfg.reward_scale = reward_scale

    device = resolve_device(cfg.device)
    set_global_seeds(cfg.seed)

    tag = cfg.run_name if cfg.run_name else cfg.agent
    run_res_dir = os.path.join(cfg.results_dir, cfg.scenario, tag, f"seed_{cfg.seed}")
    run_ckpt_dir = os.path.join(cfg.checkpoints_dir, cfg.scenario, tag, f"seed_{cfg.seed}")
    os.makedirs(run_res_dir, exist_ok=True)
    os.makedirs(run_ckpt_dir, exist_ok=True)

    envs = make_vec_env(
        scenario=cfg.scenario,
        n_actors=cfg.n_actors,
        frame_stack=frame_stack,
        img_size=cfg.img_size,
        frame_skip=frame_skip,
        seed=cfg.seed,
        flicker_prob=cfg.flicker_prob,
        sync=cfg.sync_env,
    )

    try:
        agent = build_agent(
            agent_type=cfg.agent,
            in_channels=envs.in_channels,
            n_actions=envs.n_actions,
            img_size=cfg.img_size,
            hidden_dim=cfg.hidden_dim,
            lstm_hidden_size=cfg.lstm_hidden_size,
            forget_bias=cfg.forget_bias,
            lstm_layout=cfg.lstm_layout,
        ).to(device)
        optimizer = optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)

        params = parameter_breakdown(agent)
        config_payload = {
            **asdict(cfg),
            "frame_stack": frame_stack,
            "in_channels": envs.in_channels,
            "n_actions": envs.n_actions,
            "resolved_device": str(device),
            "git_commit": get_git_commit(),
            "parameters": params,
        }
        with open(os.path.join(run_res_dir, "config.json"), "w") as f:
            json.dump(config_payload, f, indent=2)

        csv_path = os.path.join(run_res_dir, "train.csv")
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(
                [
                    "step",
                    "wall_time_sec",
                    "fps",
                    "mean_reward",
                    "mean_raw_reward",
                    "mean_episode_length",
                    "mean_progress",
                    "mean_kills",
                    "success_rate",
                    "policy_loss",
                    "value_loss",
                    "entropy",
                    "approx_kl",
                    "clip_frac",
                    "lr",
                    "ent_coef",
                ]
            )

        # Rollout storage: keep uint8 observations on CPU to save GPU VRAM
        obs_buf = torch.zeros(
            (cfg.horizon, cfg.n_actors, envs.in_channels, cfg.img_size, cfg.img_size),
            dtype=torch.uint8,
        )
        act_buf = torch.zeros((cfg.horizon, cfg.n_actors), dtype=torch.long, device=device)
        logp_buf = torch.zeros((cfg.horizon, cfg.n_actors), dtype=torch.float32, device=device)
        rew_buf = torch.zeros((cfg.horizon, cfg.n_actors), dtype=torch.float32, device=device)
        done_buf = torch.zeros((cfg.horizon, cfg.n_actors), dtype=torch.float32, device=device)
        val_buf = torch.zeros((cfg.horizon, cfg.n_actors), dtype=torch.float32, device=device)

        is_lstm = isinstance(agent, LstmActorCritic)
        if is_lstm:
            n_chunks_per_actor = cfg.horizon // cfg.seq_len
            init_h_buf = torch.zeros(
                (n_chunks_per_actor, cfg.n_actors, cfg.lstm_hidden_size),
                dtype=torch.float32,
                device=device,
            )
            init_c_buf = torch.zeros(
                (n_chunks_per_actor, cfg.n_actors, cfg.lstm_hidden_size),
                dtype=torch.float32,
                device=device,
            )
            next_lstm_state = agent.init_state(cfg.n_actors, device)

        next_obs = envs.reset()
        next_done = torch.zeros(cfg.n_actors, dtype=torch.float32, device=device)

        ep_rewards: deque[float] = deque(maxlen=cfg.log_window)
        ep_raw_rewards: deque[float] = deque(maxlen=cfg.log_window)
        ep_lengths: deque[int] = deque(maxlen=cfg.log_window)
        ep_progress: deque[float] = deque(maxlen=cfg.log_window)
        ep_kills: deque[float] = deque(maxlen=cfg.log_window)
        ep_success: deque[float] = deque(maxlen=cfg.log_window)

        step_count = 0
        best_mean_reward = float("-inf")
        start_time = time.time()

        print(
            f"[train] scenario={cfg.scenario} agent={cfg.agent} seed={cfg.seed} "
            f"device={device} n_actors={cfg.n_actors} horizon={cfg.horizon} "
            f"params={params['total']:,}"
        )

        while step_count < cfg.total_steps:
            # Linear LR decay (with floor) and linear entropy decay
            alpha = max(1.0 - step_count / max(cfg.total_steps, 1), cfg.lr_floor)
            cur_lr = cfg.lr * alpha
            for g in optimizer.param_groups:
                g["lr"] = cur_lr

            ent_frac = max(0.0, 1.0 - step_count / max(cfg.ent_decay_steps, 1))
            cur_ent_coef = cfg.ent_coef_end + (cfg.ent_coef_start - cfg.ent_coef_end) * ent_frac

            # ---- Rollout collection ---- #
            agent.eval()
            for t in range(cfg.horizon):
                obs_cpu = torch.from_numpy(next_obs)
                obs_buf[t] = obs_cpu
                done_buf[t] = next_done

                if is_lstm and t % cfg.seq_len == 0:
                    c_idx = t // cfg.seq_len
                    init_h_buf[c_idx] = next_lstm_state[0].squeeze(0)
                    init_c_buf[c_idx] = next_lstm_state[1].squeeze(0)

                obs_dev = obs_cpu.to(device)
                with torch.no_grad():
                    if is_lstm:
                        action, logp, value, next_lstm_state = agent.act(
                            obs_dev, next_lstm_state, next_done
                        )
                    else:
                        action, logp, value = agent.act(obs_dev)

                act_buf[t] = action
                logp_buf[t] = logp
                val_buf[t] = value

                next_obs, rewards, dones, infos = envs.step(action.cpu().numpy())
                rew_buf[t] = torch.from_numpy(rewards * reward_scale).to(device)
                next_done = torch.from_numpy(dones).to(device)
                step_count += cfg.n_actors

                for info in infos:
                    if "episode" in info:
                        ep = info["episode"]
                        ep_rewards.append(ep["reward"])
                        ep_raw_rewards.append(ep["raw_reward"])
                        ep_lengths.append(ep["length"])
                        ep_progress.append(ep["progress"])
                        ep_kills.append(ep["kills"])
                        ep_success.append(ep["success"])

            # Bootstrap final value
            with torch.no_grad():
                last_obs_dev = torch.from_numpy(next_obs).to(device)
                if is_lstm:
                    _, next_value, _ = agent.step(last_obs_dev, next_lstm_state, next_done)
                else:
                    _, next_value = agent(last_obs_dev)

            advantages, returns = compute_gae(
                rewards=rew_buf,
                values=val_buf,
                dones=done_buf,
                next_value=next_value,
                next_done=next_done,
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
            )

            # ---- PPO Optimization ---- #
            agent.train()
            pl_list, vl_list, ent_list, kl_list, cf_list = [], [], [], [], []

            if is_lstm:
                # Reshape (HORIZON, N, ...) -> (n_chunks_per_actor, seq_len, N, ...)
                # then permute to (seq_len, total_chunks, ...) where total_chunks = n_chunks * N
                n_c = cfg.horizon // cfg.seq_len
                total_chunks = n_c * cfg.n_actors

                c_obs = (
                    obs_buf.view(n_c, cfg.seq_len, cfg.n_actors, envs.in_channels, cfg.img_size, cfg.img_size)
                    .permute(1, 0, 2, 3, 4, 5)
                    .reshape(cfg.seq_len, total_chunks, envs.in_channels, cfg.img_size, cfg.img_size)
                )
                c_act = act_buf.view(n_c, cfg.seq_len, cfg.n_actors).permute(1, 0, 2).reshape(cfg.seq_len, total_chunks)
                c_logp = logp_buf.view(n_c, cfg.seq_len, cfg.n_actors).permute(1, 0, 2).reshape(cfg.seq_len, total_chunks)
                c_done = done_buf.view(n_c, cfg.seq_len, cfg.n_actors).permute(1, 0, 2).reshape(cfg.seq_len, total_chunks)
                c_adv = advantages.view(n_c, cfg.seq_len, cfg.n_actors).permute(1, 0, 2).reshape(cfg.seq_len, total_chunks)
                c_ret = returns.view(n_c, cfg.seq_len, cfg.n_actors).permute(1, 0, 2).reshape(cfg.seq_len, total_chunks)
                c_init_h = init_h_buf.reshape(total_chunks, cfg.lstm_hidden_size)
                c_init_c = init_c_buf.reshape(total_chunks, cfg.lstm_hidden_size)

                chunks_per_mb = max(1, cfg.batch_size // cfg.seq_len)

                for _ in range(cfg.epochs_per_update):
                    perm = torch.randperm(total_chunks)
                    for start in range(0, total_chunks, chunks_per_mb):
                        mb_cpu = perm[start : start + chunks_per_mb]
                        mb_dev = mb_cpu.to(device)

                        mb_obs = c_obs[:, mb_cpu].to(device, non_blocking=True)
                        mb_act = c_act[:, mb_dev]
                        mb_done = c_done[:, mb_dev]
                        mb_old_logp = c_logp[:, mb_dev]
                        mb_adv = c_adv[:, mb_dev]
                        mb_ret = c_ret[:, mb_dev]
                        mb_state = (
                            c_init_h[mb_dev].unsqueeze(0),
                            c_init_c[mb_dev].unsqueeze(0),
                        )

                        new_logp, entropy, new_val = agent.evaluate_sequence(
                            mb_obs, mb_act, mb_done, mb_state
                        )
                        log_ratio = new_logp - mb_old_logp
                        ratio = log_ratio.exp()

                        mb_adv_norm = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                        surr1 = ratio * mb_adv_norm
                        surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv_norm
                        policy_loss = -torch.min(surr1, surr2).mean()
                        value_loss = (new_val - mb_ret).pow(2).mean()
                        entropy_mean = entropy.mean()
                        loss = policy_loss + cfg.vf_coef * value_loss - cur_ent_coef * entropy_mean

                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                        optimizer.step()

                        with torch.no_grad():
                            approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                            clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item()
                        pl_list.append(policy_loss.item())
                        vl_list.append(value_loss.item())
                        ent_list.append(entropy_mean.item())
                        kl_list.append(approx_kl)
                        cf_list.append(clip_frac)
            else:
                b_obs = obs_buf.reshape(-1, envs.in_channels, cfg.img_size, cfg.img_size)
                b_act = act_buf.reshape(-1)
                b_logp = logp_buf.reshape(-1)
                b_adv = advantages.reshape(-1)
                b_ret = returns.reshape(-1)
                n_total = b_obs.shape[0]

                for _ in range(cfg.epochs_per_update):
                    perm = torch.randperm(n_total)
                    for start in range(0, n_total, cfg.batch_size):
                        mb_cpu = perm[start : start + cfg.batch_size]
                        mb_dev = mb_cpu.to(device)

                        mb_obs = b_obs[mb_cpu].to(device, non_blocking=True)
                        new_logp, entropy, new_val = agent.evaluate(mb_obs, b_act[mb_dev])
                        log_ratio = new_logp - b_logp[mb_dev]
                        ratio = log_ratio.exp()

                        mb_adv = b_adv[mb_dev]
                        mb_adv_norm = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                        surr1 = ratio * mb_adv_norm
                        surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv_norm
                        policy_loss = -torch.min(surr1, surr2).mean()
                        value_loss = (new_val - b_ret[mb_dev]).pow(2).mean()
                        entropy_mean = entropy.mean()
                        loss = policy_loss + cfg.vf_coef * value_loss - cur_ent_coef * entropy_mean

                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                        optimizer.step()

                        with torch.no_grad():
                            approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                            clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item()
                        pl_list.append(policy_loss.item())
                        vl_list.append(value_loss.item())
                        ent_list.append(entropy_mean.item())
                        kl_list.append(approx_kl)
                        cf_list.append(clip_frac)

            # ---- Logging & best checkpoint ---- #
            elapsed = time.time() - start_time
            fps = step_count / max(elapsed, 1e-6)
            mean_rew = float(np.mean(ep_rewards)) if ep_rewards else float("nan")
            mean_raw = float(np.mean(ep_raw_rewards)) if ep_raw_rewards else float("nan")
            mean_len = float(np.mean(ep_lengths)) if ep_lengths else float("nan")
            mean_prog = float(np.mean(ep_progress)) if ep_progress else float("nan")
            mean_kills = float(np.mean(ep_kills)) if ep_kills else float("nan")
            succ_rate = float(np.mean(ep_success)) if ep_success else float("nan")
            mean_pl, mean_vl = float(np.mean(pl_list)), float(np.mean(vl_list))
            mean_ent, mean_kl, mean_cf = (
                float(np.mean(ent_list)),
                float(np.mean(kl_list)),
                float(np.mean(cf_list)),
            )

            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow(
                    [
                        step_count,
                        f"{elapsed:.2f}",
                        f"{fps:.1f}",
                        f"{mean_rew:.4f}",
                        f"{mean_raw:.4f}",
                        f"{mean_len:.2f}",
                        f"{mean_prog:.2f}",
                        f"{mean_kills:.3f}",
                        f"{succ_rate:.4f}",
                        f"{mean_pl:.5f}",
                        f"{mean_vl:.5f}",
                        f"{mean_ent:.4f}",
                        f"{mean_kl:.5f}",
                        f"{mean_cf:.4f}",
                        f"{cur_lr:.6e}",
                        f"{cur_ent_coef:.5f}",
                    ]
                )

            print(
                f"step={step_count:>7d}/{cfg.total_steps} | fps={fps:>6.0f} | "
                f"rew={mean_rew:>7.2f} | succ={succ_rate:>5.2f} | prog={mean_prog:>6.1f} | "
                f"len={mean_len:>5.1f} | vl={mean_vl:.4f} | ent={mean_ent:.3f} | kl={mean_kl:.4f}"
            )

            if not np.isnan(mean_rew) and len(ep_rewards) >= 10 and mean_rew > best_mean_reward:
                best_mean_reward = mean_rew
                _save_checkpoint(
                    os.path.join(run_ckpt_dir, "best.pt"),
                    agent,
                    cfg,
                    envs.n_actions,
                    envs.in_channels,
                    step_count,
                    mean_rew,
                )

        final_path = os.path.join(run_ckpt_dir, "final.pt")
        _save_checkpoint(
            final_path,
            agent,
            cfg,
            envs.n_actions,
            envs.in_channels,
            step_count,
            mean_rew,
        )
        print(f"[train] Done. Saved final checkpoint to {final_path}")
        return {
            "final_checkpoint": final_path,
            "results_dir": run_res_dir,
            "final_mean_reward": mean_rew,
            "best_mean_reward": best_mean_reward,
        }
    finally:
        envs.close()
