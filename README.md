# TEK-3601 Machine Vision Project: Recurrent vs. Frame-Stacked PPO in VizDoom

This repository contains the training, evaluation, plotting, and LaTeX report code for the TEK-3601 Machine Vision exam project comparing **4-frame stacked CNN PPO** (`stack4`) against **single-frame LSTM PPO** (`lstm`) across reactive (`deadly_corridor`) and partially observable navigation (`my_way_home`) VizDoom environments.

## Repository Structure

```text
machine_vision_project/
├── src/
│   ├── envs.py           # VizDoom wrappers + DummyVecEnv / SubprocVecEnv
│   ├── models.py         # StackActorCritic (4-frame CNN) & LstmActorCritic (1-frame CNN + LSTM)
│   ├── ppo.py            # Shared GAE, sequence-chunked recurrent PPO, CSV/JSON logging
│   ├── train.py          # CLI training entrypoint
│   ├── eval.py           # 30-episode evaluation + GIF / frame-strip exporter
│   └── plot.py           # Generates IEEE-sized figures directly into report/figures/
├── tests/
│   └── test_lstm_ppo.py  # Unit tests for LSTM episode-boundary resets, chunking & GAE
├── scripts/
│   ├── aws_setup.sh      # AWS EC2 GPU bootstrap (venv, deps, CUDA/VizDoom check, pytest)
│   ├── run_pilot.sh      # 1-seed pilot across both scenarios & agents (parallelized)
│   └── run_full_sweep.sh # 3-seed full sweep + 30-episode eval (skips completed runs)
├── results/              # Lightweight CSV/JSON training & evaluation logs (git-tracked)
├── checkpoints/          # Model checkpoints & videos (git-ignored)
└── report/               # IEEEtran LaTeX report template & generated figures
```

## Local Setup (macOS / Linux)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Run unit tests locally:

```bash
pytest -v
```

Quick local smoke test (CPU/MPS, tiny step budget):

```bash
python -m src.train --scenario my_way_home --agent lstm --seed 0 --n-actors 4 --horizon 64 --seq-len 32 --total-steps 512 --sync-env
```

## Training on AWS EC2 (`g6e.8xlarge`)

Launch an Ubuntu **Deep Learning OSS Nvidia Driver AMI (PyTorch)** on **`g6e.8xlarge`** (32 vCPUs, 256 GB RAM, 1× L40S 48 GB) — or `g6e.4xlarge` with `MAX_PARALLEL=2`. Run inside `tmux` so SSH disconnects do not interrupt training:

```bash
tmux new -s vizdoom
bash scripts/aws_setup.sh
source .venv/bin/activate

# 1) Run 1-seed pilot (all 4 runs in parallel, ~15-25 min)
bash scripts/run_pilot.sh

# Monitor live progress in another tmux pane:
# tail -f logs/pilot_*.log

# 2) After inspecting pilot results, run remaining seeds (auto-skips seed 0):
bash scripts/run_full_sweep.sh
```

Commit & push `results/` (and optionally `rsync` selected `checkpoints/` media strips/GIFs) back to your local machine before terminating the EC2 instance.

## Evaluation & Plotting

Evaluate a trained checkpoint over 30 episodes and export best/worst episode visuals:

```bash
python -m src.eval --checkpoint checkpoints/my_way_home/lstm/seed_0/final.pt --episodes 30 --save-media
```

Generate all report figures from `results/` into `report/figures/`:

```bash
python -m src.plot
```

## Building the Report

Compile locally with Tectonic:

```bash
cd report && tectonic main.tex
```
