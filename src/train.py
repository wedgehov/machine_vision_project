"""CLI entrypoint for training Frame-Stacked PPO or Recurrent LSTM PPO."""

from __future__ import annotations

import argparse

from src.envs import SCENARIO_SPECS
from src.ppo import PPOConfig, train_ppo


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Stack4 or LSTM PPO on VizDoom.")
    p.add_argument(
        "--scenario",
        type=str,
        default="deadly_corridor",
        choices=list(SCENARIO_SPECS.keys()),
    )
    p.add_argument("--agent", type=str, default="stack4", choices=["stack4", "lstm"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--n-actors", type=int, default=32)
    p.add_argument("--horizon", type=int, default=256)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--epochs-per-update", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--lr-floor", type=float, default=0.3)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef-start", type=float, default=0.02)
    p.add_argument("--ent-coef-end", type=float, default=0.005)
    p.add_argument("--ent-decay-steps", type=int, default=500_000)
    p.add_argument("--img-size", type=int, default=128)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--lstm-hidden-size", type=int, default=256)
    p.add_argument("--forget-bias", type=float, default=1.0)
    p.add_argument("--lstm-layout", type=str, default="pre_fc", choices=["pre_fc", "post_fc"],
                   help="pre_fc: CNN->FC->LSTM->heads (default); post_fc: CNN->LSTM->FC->heads")
    p.add_argument("--frame-skip", type=int, default=None)
    p.add_argument("--reward-scale", type=float, default=None)
    p.add_argument("--flicker-prob", type=float, default=0.0)
    p.add_argument("--sync-env", action="store_true", help="Use single-process envs (for local debug).")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument("--checkpoints-dir", type=str, default="checkpoints")
    p.add_argument("--run-name", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    spec = SCENARIO_SPECS[args.scenario]
    total_steps = args.total_steps if args.total_steps is not None else spec.default_total_steps

    cfg = PPOConfig(
        scenario=args.scenario,
        agent=args.agent,
        seed=args.seed,
        total_steps=total_steps,
        n_actors=args.n_actors,
        horizon=args.horizon,
        seq_len=args.seq_len,
        epochs_per_update=args.epochs_per_update,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_floor=args.lr_floor,
        clip_eps=args.clip_eps,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        vf_coef=args.vf_coef,
        ent_coef_start=args.ent_coef_start,
        ent_coef_end=args.ent_coef_end,
        ent_decay_steps=args.ent_decay_steps,
        img_size=args.img_size,
        hidden_dim=args.hidden_dim,
        lstm_hidden_size=args.lstm_hidden_size,
        forget_bias=args.forget_bias,
        lstm_layout=args.lstm_layout,
        frame_skip=args.frame_skip,
        reward_scale=args.reward_scale,
        flicker_prob=args.flicker_prob,
        sync_env=args.sync_env,
        device=args.device,
        results_dir=args.results_dir,
        checkpoints_dir=args.checkpoints_dir,
        run_name=args.run_name,
    )
    train_ppo(cfg)


if __name__ == "__main__":
    main()
