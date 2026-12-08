"""Memory ablation for trained LSTM agents (used for the memory table in the report).

For one checkpoint it reports (a) evaluation performance with the LSTM state intact and with the
state reset to zero before every step, and (b) how much the action distribution changes when the
state is reset (total variation distance), split by visible and blank (flickered) frames.

  python scripts/memory_ablation.py <label> <checkpoint.pt> <episodes>
"""
import sys, numpy as np, torch
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from src.envs import VizDoomEnv
from src.models import build_agent

def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False); cfg = ck["config"]
    ag = build_agent("lstm", ck["in_channels"], ck["n_actions"], cfg["img_size"], cfg["hidden_dim"], cfg.get("lstm_hidden_size", 256), cfg.get("forget_bias", 1.0), cfg.get("lstm_layout", "pre_fc"))
    ag.load_state_dict(ck["model_state_dict"]); ag.eval(); return ag, cfg

def run(path, episodes, wipe, flicker=None, seed=10_000):
    ag, cfg = load(path); fp = cfg.get("flicker_prob", 0.0) if flicker is None else flicker
    env = VizDoomEnv(cfg["scenario"], frame_stack=1, img_size=cfg["img_size"], frame_skip=cfg["frame_skip"], seed=seed, flicker_prob=fp)
    torch.manual_seed(seed); tv_vis, tv_blank, succ, rew = [], [], [], []
    one, zero = torch.ones(1), torch.zeros(1)
    for _ in range(episodes):
        obs = env.reset(); state = ag.init_state(1, torch.device("cpu")); prev = one; done = False
        while not done:
            x = torch.from_numpy(obs).unsqueeze(0)
            with torch.no_grad():
                lg_mem, _, st_mem = ag.step(x, state, prev)
                lg_no, _, st_no = ag.step(x, state, one)          # same frame, memory zeroed
            p_mem, p_no = torch.softmax(lg_mem, -1), torch.softmax(lg_no, -1)
            if prev.item() == 0:
                (tv_blank if obs.max() == 0 else tv_vis).append(0.5 * (p_mem - p_no).abs().sum().item())
            p = p_no if wipe else p_mem
            a = int(torch.multinomial(p, 1).item()); state = st_no if wipe else st_mem; prev = zero
            obs, _, done, info = env.step(a)
        succ.append(info["episode"]["success"]); rew.append(info["episode"]["reward"])
    env.close()
    return np.mean(succ), np.mean(rew), (np.mean(tv_vis) if tv_vis else float("nan")), (np.mean(tv_blank) if tv_blank else float("nan"))

if __name__ == "__main__":
    name, path, eps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    s, r, tvv, tvb = run(path, eps, wipe=False); s2, r2, _, _ = run(path, eps, wipe=True)
    import json; print("JSON " + json.dumps(dict(name=name, succ=float(s), rew=float(r), succ_wiped=float(s2), rew_wiped=float(r2), tv_vis=float(tvv), tv_blank=float(tvb))))
    print(f"{name:34s} memory intact: succ={s:.2f} reward={r:7.1f} | memory wiped: succ={s2:.2f} reward={r2:7.1f} | policy change when wiped (0=none,1=total): visible={tvv:.2f} blank={tvb:.2f}")
