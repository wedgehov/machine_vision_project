# TEK-3601 Machine Vision Project: Recurrent vs. Frame-Stacked PPO in ViZDoom

Code, results and report for a TEK-3601 Machine Vision exam project. It compares two PPO agents that differ only in how they handle time:

- **`stack4`**: a CNN that receives the last 4 RGB frames
- **`lstm`**: the same CNN on a single frame, followed by an LSTM

The agents are tested in `deadly_corridor`, in `deadly_corridor` with 50% or 75% of the frames blacked out ("flicker"), and in the `my_way_home` maze. The report is in [`report/main.pdf`](report/main.pdf).

## Repository Structure

```text
machine_vision_project/
├── src/
│   ├── envs.py            # ViZDoom wrappers (incl. flicker) + DummyVecEnv / SubprocVecEnv
│   ├── models.py          # StackActorCritic (4-frame CNN) & LstmActorCritic (1-frame CNN + LSTM)
│   ├── ppo.py             # Shared PPO loop, GAE, sequence-chunked recurrent updates, CSV/JSON logging
│   ├── train.py           # CLI training entrypoint
│   ├── eval.py            # 30-episode evaluation + GIF / frame-strip export
│   ├── plot.py            # Quick-look curves from a results directory
│   └── plot_report.py     # The figures used in the report (from results_v2/)
├── tests/
│   └── test_lstm_ppo.py   # Unit tests: hidden-state resets, chunked vs. step-by-step LSTM, GAE
├── scripts/
│   ├── runpod_setup.sh    # Prepare a RunPod pod (dependencies, CUDA/ViZDoom check, unit tests)
│   ├── run_full_sweep.sh  # Train + evaluate a set of runs in parallel (skips finished runs)
│   ├── run_pilot.sh       # Optional 1-seed check of both scenarios and agents
│   ├── memory_ablation.py # Evaluate an LSTM checkpoint with its memory erased at every step
│   └── make_scenario_figure.py
├── results/               # Preliminary round: training logs (CSV) and evaluations (JSON)
├── results_v2/            # Main round and LSTM-layout round, plus memory_ablation.json
├── checkpoints*/          # Model checkpoints and episode GIFs (git-ignored)
└── report/                # LaTeX report (IEEEtran) and figures
```

## Local Setup (macOS / Linux)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Run the unit tests:

```bash
pytest -v
```

Quick smoke test (CPU/MPS, a few hundred steps):

```bash
python -m src.train --scenario my_way_home --agent lstm --seed 0 --n-actors 4 --horizon 64 --seq-len 32 --total-steps 512 --sync-env
```

## Training on RunPod

All runs in the report were made on [RunPod](https://www.runpod.io/) GPU pods. ViZDoom renders on the CPU and each run starts 32 game processes, so a pod needs CPU cores as well as a GPU. The setup that was used:

- one pod per agent and condition: **1 GPU, at least 16 vCPUs, about 32 GB RAM or more**
- RunPod's PyTorch container (`runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`), with SSH enabled
- the three seeds of the condition running side by side on that pod (`MAX_PARALLEL=3`)

The GPU type does not matter much, since the networks are small. The runs used whatever was available (RTX 3090 / 4090 / 5090, L40S, A100). A 2M-step run takes about 50-75 minutes for `stack4` and 25-45 minutes for `lstm`.

On the pod:

```bash
git clone https://github.com/wedgehov/machine_vision_project.git
cd machine_vision_project
bash scripts/runpod_setup.sh     # installs dependencies, checks CUDA + ViZDoom, runs the unit tests

# Example: LSTM in deadly_corridor with 50% flicker, seeds 0-2 (main round settings)
mkdir -p logs
nohup env MAX_PARALLEL=3 SCENARIOS=deadly_corridor AGENTS=lstm SEEDS="0 1 2" \
  RUN_SUFFIX=_flicker50 EXTRA_TRAIN_ARGS="--ent-decay-steps 2000000 --flicker-prob 0.5" \
  RESULTS_DIR=results_v2 CHECKPOINTS_DIR=checkpoints_v2 \
  bash scripts/run_full_sweep.sh > logs/sweep_main.log 2>&1 &

tail -f logs/sweep_*_seed*.log   # live progress, one log per run
```

`nohup` keeps the runs going if the SSH connection drops. The script trains the runs in parallel and evaluates each final checkpoint for 30 episodes when its training is done. It prints `Full sweep complete` in `logs/sweep_main.log` at the end.

Then copy the results off the pod and terminate it (the pods have no `rsync`, so `tar` over SSH is used):

```bash
# on your own machine
ssh -p <port> root@<pod-ip> 'cd machine_vision_project && tar cf - results_v2 logs checkpoints_v2' | tar xf -
```

## Experiments in the Report

Three rounds of runs, each run 2M steps, seeds 0-2 per condition (48 runs in total):

| Round | Output | What |
|---|---|---|
| Preliminary | `results/` | `stack4` vs `lstm` in `deadly_corridor` and `my_way_home`, entropy coefficient decayed over the first 500k steps (the default) |
| Main | `results_v2/<scenario>/{stack4,lstm}[_flicker50,_flicker75]/` | entropy decayed over the whole run (`--ent-decay-steps 2000000`); adds `deadly_corridor` with flicker 0.5 and 0.75 |
| LSTM layout | `results_v2/<scenario>/lstm_postfc[_flickerNN]/` | LSTM directly on the CNN features (`--lstm-layout post_fc`), main round settings |

The settings per condition, used with the command above:

| Condition | `SCENARIOS` | `RUN_SUFFIX` | extra in `EXTRA_TRAIN_ARGS` |
|---|---|---|---|
| Corridor | `deadly_corridor` | *(empty)* | |
| Corridor, flicker 0.5 | `deadly_corridor` | `_flicker50` | `--flicker-prob 0.5` |
| Corridor, flicker 0.75 | `deadly_corridor` | `_flicker75` | `--flicker-prob 0.75` |
| Maze | `my_way_home` | *(empty)* | |

For the LSTM-layout round, use `AGENTS=lstm`, put `_postfc` first in `RUN_SUFFIX` (for example `_postfc_flicker50`) and add `--lstm-layout post_fc`. The preliminary round is the plain `MAX_PARALLEL=3 SCENARIOS=... AGENTS=... SEEDS="0 1 2" bash scripts/run_full_sweep.sh` with no extra arguments.

## Evaluation, Figures and Memory Ablation

Evaluate a checkpoint for 30 episodes and save the best and worst episode as GIFs and frame strips:

```bash
python -m src.eval --checkpoint checkpoints_v2/my_way_home/lstm/seed_0/final.pt --episodes 30 --save-media
```

Report figures, and the memory ablation whose results are in `results_v2/memory_ablation.json`:

```bash
python -m src.plot_report                      # report/figures/curves_v2.png, eval_v2.png
python scripts/make_scenario_figure.py         # report/figures/scenarios.png
python scripts/memory_ablation.py <label> checkpoints_v2/<scenario>/<run>/seed_0/final.pt 30
```

## Building the Report

```bash
cd report && tectonic main.tex
```
