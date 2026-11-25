"""VizDoom environment wrappers and lightweight vectorized runners.

Supports:
- ``deadly_corridor``: matches the course PPO notebook (skill 5, 12 actions,
  frame_skip=2, reward shaping, progress tracking).
- ``my_way_home``: partially observable 3D maze navigation (5 built-in actions:
  turn left/right, move forward/left/right, frame_skip=4, pure built-in rewards,
  success tracking).
- ``basic``: minimal reactive baseline (3 actions, frame_skip=4).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import multiprocessing as mp
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import vizdoom as vzd


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    cfg: str
    frame_skip: int
    reward_scale: float
    default_total_steps: int
    doom_skill: Optional[int] = None


SCENARIO_SPECS: Dict[str, ScenarioSpec] = {
    "deadly_corridor": ScenarioSpec(
        name="deadly_corridor",
        cfg="deadly_corridor.cfg",
        frame_skip=2,
        reward_scale=0.01,
        default_total_steps=2_000_000,
        doom_skill=5,
    ),
    "my_way_home": ScenarioSpec(
        name="my_way_home",
        cfg="my_way_home.cfg",
        frame_skip=4,
        reward_scale=1.0,
        default_total_steps=2_000_000,
        doom_skill=None,
    ),
    "basic": ScenarioSpec(
        name="basic",
        cfg="basic.cfg",
        frame_skip=4,
        reward_scale=0.01,
        default_total_steps=200_000,
        doom_skill=None,
    ),
}

DEADLY_CORRIDOR_ACTIONS: List[List[int]] = [
    [0, 0, 0, 0, 0, 1, 0],  # turn left
    [0, 0, 0, 0, 0, 0, 1],  # turn right
    [0, 0, 1, 0, 0, 0, 0],  # shoot
    [0, 0, 0, 1, 0, 0, 0],  # forward
    [0, 0, 1, 1, 0, 0, 0],  # forward + shoot
    [1, 0, 1, 0, 0, 0, 0],  # strafe left + shoot
    [0, 1, 1, 0, 0, 0, 0],  # strafe right + shoot
    [0, 0, 1, 0, 0, 1, 0],  # turn left + shoot
    [0, 0, 1, 0, 0, 0, 1],  # turn right + shoot
    [1, 0, 0, 1, 0, 0, 0],  # forward + strafe left
    [0, 1, 0, 1, 0, 0, 0],  # forward + strafe right
    [0, 0, 0, 0, 1, 0, 0],  # backward
]

# Reward shaping constants matching course VizDoomPPO_corridor_scene.ipynb
CORRIDOR_DMG_REWARD = 2.0
CORRIDOR_KILL_REWARD = 200.0
CORRIDOR_DEATH_PENALTY = 100.0


class VizDoomEnv:
    """Single VizDoom instance returning RGB uint8 frames stacked by ``frame_stack``."""

    def __init__(
        self,
        scenario: str,
        frame_stack: int = 4,
        img_size: int = 128,
        frame_skip: Optional[int] = None,
        seed: int = 0,
        flicker_prob: float = 0.0,
        doom_skill: Optional[int] = None,
    ) -> None:
        if scenario not in SCENARIO_SPECS:
            raise ValueError(
                f"Unknown scenario '{scenario}'. Choose from {list(SCENARIO_SPECS)}."
            )
        self.spec = SCENARIO_SPECS[scenario]
        self.scenario = scenario
        self.frame_stack = frame_stack
        self.img_size = img_size
        self.frame_skip = frame_skip if frame_skip is not None else self.spec.frame_skip
        self.flicker_prob = float(flicker_prob)
        self.rng = np.random.default_rng(seed)

        cfg = self.spec.cfg
        if not os.path.isfile(cfg):
            cfg = os.path.join(vzd.scenarios_path, cfg)

        self.game = vzd.DoomGame()
        self.game.load_config(cfg)
        self.game.set_window_visible(False)
        self.game.set_screen_format(vzd.ScreenFormat.RGB24)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
        self.game.set_seed(int(seed))

        if self.scenario == "deadly_corridor":
            self.game.add_available_game_variable(vzd.GameVariable.DAMAGECOUNT)
            self.game.add_available_game_variable(vzd.GameVariable.HEALTH)
            self.game.add_available_game_variable(vzd.GameVariable.POSITION_X)
            self.game.add_available_game_variable(vzd.GameVariable.KILLCOUNT)
            skill = doom_skill if doom_skill is not None else self.spec.doom_skill
            if skill is not None:
                self.game.set_doom_skill(int(skill))

        self.game.init()

        if self.scenario == "deadly_corridor":
            self.actions = DEADLY_CORRIDOR_ACTIONS
        else:
            n_buttons = self.game.get_available_buttons_size()
            self.actions = np.eye(n_buttons, dtype=int).tolist()

        self.n_actions = len(self.actions)
        self.in_channels = self.frame_stack * 3
        self.frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)

        # Episode tracking
        self.prev_dmg = 0.0
        self.prev_hp = 100.0
        self.prev_kills = 0.0
        self.start_x = 0.0
        self.last_x = 0.0
        self.ep_reward = 0.0
        self.ep_raw_reward = 0.0
        self.ep_steps = 0

    def _raw_rgb(self) -> np.ndarray:
        """Return raw RGB frame as (H, W, 3) uint8 for visualization."""
        state = self.game.get_state()
        if state is None or state.screen_buffer is None:
            return np.zeros((240, 320, 3), dtype=np.uint8)
        img = state.screen_buffer
        if img.ndim == 3 and img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))
        return np.asarray(img, dtype=np.uint8)

    def _frame(self, allow_flicker: bool = True) -> np.ndarray:
        """Return one resized RGB frame as (3, img_size, img_size) uint8."""
        if allow_flicker and self.flicker_prob > 0.0 and self.rng.random() < self.flicker_prob:
            return np.zeros((3, self.img_size, self.img_size), dtype=np.uint8)

        img = self._raw_rgb()
        pil_img = Image.fromarray(img).convert("RGB").resize(
            (self.img_size, self.img_size), Image.BILINEAR
        )
        arr = np.asarray(pil_img, dtype=np.uint8)
        return np.transpose(arr, (2, 0, 1))

    def get_render_frame(self) -> np.ndarray:
        """Current raw RGB frame (H, W, 3) uint8 for saving GIFs / figures."""
        return self._raw_rgb()

    def reset(self) -> np.ndarray:
        self.game.new_episode()
        self.ep_reward = 0.0
        self.ep_raw_reward = 0.0
        self.ep_steps = 0

        if self.scenario == "deadly_corridor":
            self.prev_dmg = 0.0
            self.prev_hp = float(self.game.get_game_variable(vzd.GameVariable.HEALTH))
            self.prev_kills = 0.0
            self.start_x = float(self.game.get_game_variable(vzd.GameVariable.POSITION_X))
            self.last_x = self.start_x

        first = self._frame(allow_flicker=False)
        self.frames.clear()
        self.frames.extend([first] * self.frame_stack)
        return np.concatenate(list(self.frames), axis=0)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        raw_reward = float(self.game.make_action(self.actions[action], self.frame_skip))
        done = bool(self.game.is_episode_finished())
        reward = raw_reward

        if self.scenario == "deadly_corridor":
            if not done:
                dmg = float(self.game.get_game_variable(vzd.GameVariable.DAMAGECOUNT))
                hp = float(self.game.get_game_variable(vzd.GameVariable.HEALTH))
                kills = float(self.game.get_game_variable(vzd.GameVariable.KILLCOUNT))
                reward += CORRIDOR_DMG_REWARD * (dmg - self.prev_dmg)
                reward -= max(self.prev_hp - hp, 0.0)
                reward += CORRIDOR_KILL_REWARD * (kills - self.prev_kills)
                self.prev_dmg, self.prev_hp, self.prev_kills = dmg, hp, kills
                self.last_x = float(self.game.get_game_variable(vzd.GameVariable.POSITION_X))
            elif self.game.is_player_dead():
                reward -= CORRIDOR_DEATH_PENALTY

        self.ep_reward += reward
        self.ep_raw_reward += raw_reward
        self.ep_steps += 1

        frame = self.frames[-1] if done else self._frame(allow_flicker=True)
        self.frames.append(frame)
        obs = np.concatenate(list(self.frames), axis=0)

        info: Dict[str, Any] = {}
        if done:
            progress = (
                self.last_x - self.start_x if self.scenario == "deadly_corridor" else 0.0
            )
            if self.scenario == "my_way_home":
                success = float(self.ep_raw_reward > 0.5)
            elif self.scenario == "basic":
                success = float(self.ep_raw_reward > 0.0)
            else:
                # Reached vest at end of deadly corridor (~1312 units) or high progress
                success = float(not self.game.is_player_dead() and progress > 1000.0)

            info["episode"] = {
                "reward": self.ep_reward,
                "raw_reward": self.ep_raw_reward,
                "length": self.ep_steps,
                "progress": progress,
                "kills": self.prev_kills,
                "success": success,
            }

        return obs, reward, done, info

    def close(self) -> None:
        self.game.close()


class DummyVecEnv:
    """Synchronous vectorized wrapper with immediate auto-reset on episode done."""

    def __init__(self, env_fns: List[Callable[[], VizDoomEnv]]) -> None:
        self.envs = [fn() for fn in env_fns]
        self.num_envs = len(self.envs)
        self.n_actions = self.envs[0].n_actions
        self.in_channels = self.envs[0].in_channels
        self.img_size = self.envs[0].img_size

    def reset(self) -> np.ndarray:
        return np.stack([env.reset() for env in self.envs], axis=0)

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        obs_list = []
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=np.float32)
        infos: List[Dict[str, Any]] = []

        for i, (env, act) in enumerate(zip(self.envs, actions)):
            o, r, d, info = env.step(int(act))
            rewards[i] = r
            dones[i] = float(d)
            if d:
                o = env.reset()
            obs_list.append(o)
            infos.append(info)

        return np.stack(obs_list, axis=0), rewards, dones, infos

    def close(self) -> None:
        for env in self.envs:
            env.close()


def _worker_loop(
    remote: mp.connection.Connection,
    parent_remote: mp.connection.Connection,
    env_kwargs: Dict[str, Any],
) -> None:
    parent_remote.close()
    env = VizDoomEnv(**env_kwargs)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, reward, done, info = env.step(int(data))
                if done:
                    obs = env.reset()
                remote.send((obs, reward, float(done), info))
            elif cmd == "reset":
                remote.send(env.reset())
            elif cmd == "spec":
                remote.send((env.n_actions, env.in_channels, env.img_size))
            elif cmd == "close":
                env.close()
                remote.close()
                break
            else:
                raise NotImplementedError(f"Unknown command: {cmd}")
    except KeyboardInterrupt:
        env.close()


class SubprocVecEnv:
    """Multiprocessing vectorized VizDoom runner using 'spawn' for CUDA/macOS safety."""

    def __init__(self, env_kwargs_list: List[Dict[str, Any]]) -> None:
        self.num_envs = len(env_kwargs_list)
        ctx = mp.get_context("spawn")
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(self.num_envs)])
        self.processes = []
        for work_remote, remote, kwargs in zip(self.work_remotes, self.remotes, env_kwargs_list):
            proc = ctx.Process(
                target=_worker_loop,
                args=(work_remote, remote, kwargs),
                daemon=True,
            )
            proc.start()
            self.processes.append(proc)
            work_remote.close()

        self.remotes[0].send(("spec", None))
        self.n_actions, self.in_channels, self.img_size = self.remotes[0].recv()
        self._closed = False

    def reset(self) -> np.ndarray:
        for remote in self.remotes:
            remote.send(("reset", None))
        return np.stack([remote.recv() for remote in self.remotes], axis=0)

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        for remote, act in zip(self.remotes, actions):
            remote.send(("step", int(act)))
        results = [remote.recv() for remote in self.remotes]
        obs_list, rew_list, done_list, infos = zip(*results)
        return (
            np.stack(obs_list, axis=0),
            np.asarray(rew_list, dtype=np.float32),
            np.asarray(done_list, dtype=np.float32),
            list(infos),
        )

    def close(self) -> None:
        if self._closed:
            return
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for proc in self.processes:
            proc.join(timeout=5)
        self._closed = True


def make_vec_env(
    scenario: str,
    n_actors: int,
    frame_stack: int,
    img_size: int = 128,
    frame_skip: Optional[int] = None,
    seed: int = 0,
    flicker_prob: float = 0.0,
    sync: bool = False,
) -> DummyVecEnv | SubprocVecEnv:
    """Create a vectorized VizDoom environment."""
    kwargs_list = [
        dict(
            scenario=scenario,
            frame_stack=frame_stack,
            img_size=img_size,
            frame_skip=frame_skip,
            seed=seed * 1000 + i,
            flicker_prob=flicker_prob,
        )
        for i in range(n_actors)
    ]
    if sync or n_actors == 1:
        return DummyVecEnv([lambda kw=kw: VizDoomEnv(**kw) for kw in kwargs_list])
    return SubprocVecEnv(kwargs_list)
