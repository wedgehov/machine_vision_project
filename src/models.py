"""Actor-Critic architectures for Frame-Stacked PPO and Recurrent (LSTM) PPO.

Both architectures share the exact same 3-layer Nature CNN visual backbone and
orthogonal initialization scheme so that the comparison isolates temporal
representation (4-frame stack vs. 1-frame + LSTM).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


LSTMState = Tuple[torch.Tensor, torch.Tensor]


def init_layer(layer: nn.Module, gain: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Module:
    """Apply CleanRL/PPO orthogonal weight initialization."""
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class NatureCNN(nn.Module):
    """3-layer Nature DQN/PPO CNN matching the course VizDoom notebooks."""

    def __init__(
        self, in_channels: int, img_size: int = 128, hidden_dim: int = 256, use_fc: bool = True
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            init_layer(nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)),
            nn.ReLU(),
            init_layer(nn.Conv2d(32, 64, kernel_size=4, stride=2)),
            nn.ReLU(),
            init_layer(nn.Conv2d(64, 64, kernel_size=3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_features = self.conv(torch.zeros(1, in_channels, img_size, img_size)).shape[1]
        self.n_conv_features = n_features
        self.use_fc = use_fc
        if use_fc:
            self.fc = nn.Sequential(
                init_layer(nn.Linear(n_features, hidden_dim)),
                nn.ReLU(),
            )
            self.out_dim = hidden_dim
        else:
            # Raw flattened conv features (used when the LSTM sits directly on the CNN)
            self.out_dim = n_features
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float() / 255.0
        h = self.conv(x)
        return self.fc(h) if self.use_fc else h


class StackActorCritic(nn.Module):
    """Feedforward Actor-Critic operating on stacked RGB frames (4 x 3 = 12 channels)."""

    is_recurrent: bool = False

    def __init__(
        self,
        in_channels: int,
        n_actions: int,
        img_size: int = 128,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = NatureCNN(in_channels, img_size=img_size, hidden_dim=hidden_dim)
        self.actor = init_layer(nn.Linear(hidden_dim, n_actions), gain=0.01)
        self.critic = init_layer(nn.Linear(hidden_dim, 1), gain=1.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.actor(h), self.critic(h).squeeze(-1)

    def act(
        self, x: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        action = logits.argmax(dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), value

    def evaluate(
        self, x: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        return dist.log_prob(action), dist.entropy(), value


class LstmActorCritic(nn.Module):
    """Recurrent Actor-Critic operating on single RGB frames (3 channels) + LSTM.

    ``lstm_layout`` selects where the fully connected layer sits:
    - ``"pre_fc"``  (default): CNN -> FC + ReLU -> LSTM -> linear heads (CleanRL layout)
    - ``"post_fc"``: CNN -> LSTM -> FC + ReLU -> linear heads (LSTM directly on conv
      features, as in DRQN, followed by a fully connected layer)
    """

    is_recurrent: bool = True

    def __init__(
        self,
        in_channels: int,
        n_actions: int,
        img_size: int = 128,
        hidden_dim: int = 256,
        lstm_hidden_size: int = 256,
        forget_bias: float = 1.0,
        lstm_layout: str = "pre_fc",
    ) -> None:
        super().__init__()
        if lstm_layout not in ("pre_fc", "post_fc"):
            raise ValueError(f"Unknown lstm_layout '{lstm_layout}'. Expected 'pre_fc' or 'post_fc'.")
        self.lstm_layout = lstm_layout
        self.encoder = NatureCNN(
            in_channels, img_size=img_size, hidden_dim=hidden_dim, use_fc=(lstm_layout == "pre_fc")
        )
        self.lstm_hidden_size = lstm_hidden_size
        self.lstm = nn.LSTM(self.encoder.out_dim, lstm_hidden_size)

        # CleanRL orthogonal LSTM initialization + positive forget-gate bias
        for name, param in self.lstm.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0.0)
                if "bias_ih" in name:
                    # PyTorch LSTM gate order: (i, f, g, o)
                    param.data[lstm_hidden_size : 2 * lstm_hidden_size].fill_(forget_bias)
            elif "weight" in name:
                nn.init.orthogonal_(param, gain=1.0)

        if lstm_layout == "post_fc":
            self.post_fc: nn.Module = nn.Sequential(
                init_layer(nn.Linear(lstm_hidden_size, hidden_dim)),
                nn.ReLU(),
            )
            head_dim = hidden_dim
        else:
            self.post_fc = nn.Identity()
            head_dim = lstm_hidden_size

        self.actor = init_layer(nn.Linear(head_dim, n_actions), gain=0.01)
        self.critic = init_layer(nn.Linear(head_dim, 1), gain=1.0)

    def init_state(self, batch_size: int, device: torch.device) -> LSTMState:
        h = torch.zeros(1, batch_size, self.lstm_hidden_size, device=device)
        c = torch.zeros(1, batch_size, self.lstm_hidden_size, device=device)
        return (h, c)

    def _run_lstm_sequence(
        self,
        features: torch.Tensor,
        state: LSTMState,
        dones: torch.Tensor,
    ) -> Tuple[torch.Tensor, LSTMState]:
        """Unroll LSTM over ``features`` of shape (T, B, D) masking episode resets.

        ``dones[t] == 1`` indicates that step ``t`` is the FIRST observation of a
        new episode, so ``state`` is zeroed BEFORE encoding ``features[t]``.
        """
        h, c = state
        outputs = []
        seq_len = features.shape[0]
        for t in range(seq_len):
            mask = (1.0 - dones[t]).view(1, -1, 1)
            h = h * mask
            c = c * mask
            out_t, (h, c) = self.lstm(features[t : t + 1], (h, c))
            outputs.append(out_t)
        return torch.cat(outputs, dim=0), (h, c)

    def step(
        self,
        x: torch.Tensor,
        state: LSTMState,
        done: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, LSTMState]:
        """Single rollout step for batched envs: x is (B, C, H, W), done is (B,)."""
        feat = self.encoder(x).unsqueeze(0)  # (1, B, D)
        out, next_state = self._run_lstm_sequence(feat, state, done.unsqueeze(0))
        out = self.post_fc(out.squeeze(0))  # (B, H)
        return self.actor(out), self.critic(out).squeeze(-1), next_state

    def act(
        self,
        x: torch.Tensor,
        state: LSTMState,
        done: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, LSTMState]:
        logits, value, next_state = self.step(x, state, done)
        dist = Categorical(logits=logits)
        action = logits.argmax(dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), value, next_state

    def evaluate_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        done_seq: torch.Tensor,
        init_state: LSTMState,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate sequence chunks: obs_seq (T, B, C, H, W), act_seq/done_seq (T, B)."""
        seq_len, batch_size = obs_seq.shape[:2]
        flat_obs = obs_seq.reshape(seq_len * batch_size, *obs_seq.shape[2:])
        features = self.encoder(flat_obs).reshape(seq_len, batch_size, -1)
        lstm_out, _ = self._run_lstm_sequence(features, init_state, done_seq)
        lstm_out = self.post_fc(lstm_out)
        logits = self.actor(lstm_out)
        values = self.critic(lstm_out).squeeze(-1)
        dist = Categorical(logits=logits)
        return dist.log_prob(act_seq), dist.entropy(), values


def build_agent(
    agent_type: str,
    in_channels: int,
    n_actions: int,
    img_size: int = 128,
    hidden_dim: int = 256,
    lstm_hidden_size: int = 256,
    forget_bias: float = 1.0,
    lstm_layout: str = "pre_fc",
) -> StackActorCritic | LstmActorCritic:
    if agent_type == "stack4":
        return StackActorCritic(
            in_channels=in_channels,
            n_actions=n_actions,
            img_size=img_size,
            hidden_dim=hidden_dim,
        )
    if agent_type == "lstm":
        return LstmActorCritic(
            in_channels=in_channels,
            n_actions=n_actions,
            img_size=img_size,
            hidden_dim=hidden_dim,
            lstm_hidden_size=lstm_hidden_size,
            forget_bias=forget_bias,
            lstm_layout=lstm_layout,
        )
    raise ValueError(f"Unknown agent_type '{agent_type}'. Expected 'stack4' or 'lstm'.")


def parameter_breakdown(model: nn.Module) -> Dict[str, int]:
    """Return parameter counts by top-level component for reporting."""
    breakdown: Dict[str, int] = {}
    for name, module in model.named_children():
        breakdown[name] = sum(p.numel() for p in module.parameters())
    breakdown["total"] = sum(p.numel() for p in model.parameters())
    return breakdown
