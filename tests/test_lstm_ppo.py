"""Unit tests verifying LSTM episode masking, sequence chunking, and GAE math."""

from __future__ import annotations

import pytest
import torch

from src.models import LstmActorCritic, StackActorCritic, parameter_breakdown
from src.ppo import compute_gae


def test_parameter_counts_and_shapes() -> None:
    stack_agent = StackActorCritic(in_channels=12, n_actions=3, img_size=128)
    lstm_agent = LstmActorCritic(in_channels=3, n_actions=3, img_size=128)

    obs_stack = torch.randint(0, 256, (4, 12, 128, 128), dtype=torch.uint8)
    a, lp, v = stack_agent.act(obs_stack)
    assert a.shape == (4,) and lp.shape == (4,) and v.shape == (4,)

    obs_single = torch.randint(0, 256, (4, 3, 128, 128), dtype=torch.uint8)
    state = lstm_agent.init_state(4, torch.device("cpu"))
    dones = torch.zeros(4)
    a2, lp2, v2, next_state = lstm_agent.act(obs_single, state, dones)
    assert a2.shape == (4,) and lp2.shape == (4,) and v2.shape == (4,)
    assert next_state[0].shape == (1, 4, 256)

    p_stack = parameter_breakdown(stack_agent)
    p_lstm = parameter_breakdown(lstm_agent)
    assert p_stack["total"] > 2_000_000
    assert p_lstm["total"] > p_stack["total"]


def test_lstm_done_resets_hidden_state() -> None:
    """When done[i] == 1, step() must completely ignore previous hidden state."""
    torch.manual_seed(42)
    agent = LstmActorCritic(in_channels=3, n_actions=3, img_size=84)
    agent.eval()

    obs = torch.randint(0, 256, (2, 3, 84, 84), dtype=torch.uint8)
    zero_state = agent.init_state(2, torch.device("cpu"))
    noisy_state = (torch.randn(1, 2, 256) * 5.0, torch.randn(1, 2, 256) * 5.0)

    # Env 0 resets (done=1), Env 1 continues (done=0)
    done = torch.tensor([1.0, 0.0])
    logits_noisy, val_noisy, _ = agent.step(obs, noisy_state, done)
    logits_zero, val_zero, _ = agent.step(obs, zero_state, torch.zeros(2))

    # Env 0 must match zero_state exactly; Env 1 must differ
    assert torch.allclose(logits_noisy[0], logits_zero[0], atol=1e-6)
    assert torch.allclose(val_noisy[0], val_zero[0], atol=1e-6)
    assert not torch.allclose(logits_noisy[1], logits_zero[1], atol=1e-4)


@pytest.mark.parametrize("lstm_layout", ["pre_fc", "post_fc"])
def test_rollout_matches_chunked_evaluate_sequence(lstm_layout: str) -> None:
    """Chunked BPTT evaluation must exactly reproduce step-by-step rollout outputs."""
    torch.manual_seed(7)
    horizon, seq_len, n_actors = 16, 4, 3
    agent = LstmActorCritic(
        in_channels=3, n_actions=4, img_size=64, hidden_dim=32, lstm_hidden_size=32, lstm_layout=lstm_layout
    )
    agent.eval()

    obs_buf = torch.randint(0, 256, (horizon, n_actors, 3, 64, 64), dtype=torch.uint8)
    act_buf = torch.zeros((horizon, n_actors), dtype=torch.long)
    logp_buf = torch.zeros((horizon, n_actors))
    val_buf = torch.zeros((horizon, n_actors))

    # Deliberately place episode resets at t=0, mid-chunk, and chunk boundaries
    done_buf = torch.zeros((horizon, n_actors))
    done_buf[0, 1] = 1.0
    done_buf[2, 0] = 1.0
    done_buf[4, 2] = 1.0  # right on chunk boundary!
    done_buf[11, 1] = 1.0

    n_chunks = horizon // seq_len
    init_h_buf = torch.zeros((n_chunks, n_actors, 32))
    init_c_buf = torch.zeros((n_chunks, n_actors, 32))
    state = (torch.randn(1, n_actors, 32), torch.randn(1, n_actors, 32))

    with torch.no_grad():
        for t in range(horizon):
            if t % seq_len == 0:
                init_h_buf[t // seq_len] = state[0].squeeze(0)
                init_c_buf[t // seq_len] = state[1].squeeze(0)
            action, logp, val, state = agent.act(obs_buf[t], state, done_buf[t])
            act_buf[t] = action
            logp_buf[t] = logp
            val_buf[t] = val

    # Now reshape into chunks exactly as src/ppo.py does
    total_chunks = n_chunks * n_actors
    c_obs = obs_buf.view(n_chunks, seq_len, n_actors, 3, 64, 64).permute(1, 0, 2, 3, 4, 5).reshape(seq_len, total_chunks, 3, 64, 64)
    c_act = act_buf.view(n_chunks, seq_len, n_actors).permute(1, 0, 2).reshape(seq_len, total_chunks)
    c_done = done_buf.view(n_chunks, seq_len, n_actors).permute(1, 0, 2).reshape(seq_len, total_chunks)
    c_logp_ref = logp_buf.view(n_chunks, seq_len, n_actors).permute(1, 0, 2).reshape(seq_len, total_chunks)
    c_val_ref = val_buf.view(n_chunks, seq_len, n_actors).permute(1, 0, 2).reshape(seq_len, total_chunks)
    c_init_h = init_h_buf.reshape(total_chunks, 32).unsqueeze(0)
    c_init_c = init_c_buf.reshape(total_chunks, 32).unsqueeze(0)

    with torch.no_grad():
        eval_logp, _, eval_val = agent.evaluate_sequence(c_obs, c_act, c_done, (c_init_h, c_init_c))

    assert torch.allclose(eval_logp, c_logp_ref, atol=1e-5)
    assert torch.allclose(eval_val, c_val_ref, atol=1e-5)


def test_gae_terminal_masking() -> None:
    """GAE must not bootstrap across episode boundaries."""
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    values = torch.tensor([[0.5], [0.5], [0.5]])
    # Episode ends after t=0 (so dones[1] == 1.0 marks obs[1] as new episode)
    dones = torch.tensor([[0.0], [1.0], [0.0]])
    next_value = torch.tensor([10.0])
    next_done = torch.tensor([1.0])  # episode also ends after t=2

    adv, ret = compute_gae(rewards, values, dones, next_value, next_done, gamma=0.99, gae_lambda=0.95)

    # At t=0, terminated -> return must be strictly reward[0] = 1.0
    assert torch.isclose(ret[0, 0], torch.tensor(1.0), atol=1e-6)
    # At t=2, terminated -> return must be strictly reward[2] = 3.0 (not bootstrapping 10.0)
    assert torch.isclose(ret[2, 0], torch.tensor(3.0), atol=1e-6)
    # At t=1, nonterminal -> delta_1 = 2.0 + 0.99*0.5 - 0.5 = 1.995; adv_2 = 2.5
    expected_adv_1 = 1.995 + 0.99 * 0.95 * 2.5
    assert torch.isclose(adv[1, 0], torch.tensor(expected_adv_1), atol=1e-5)
