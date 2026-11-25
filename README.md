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
│   ├── runpod_setup.sh   # RunPod environment bootstrap
│   ├── run_pilot.sh      # 1-seed pilot across both scenarios and agents
│   └── run_full_sweep.sh # 3-seed full sweep + 30-episode evaluation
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

## Training on RunPod

On a RunPod GPU pod (recommended: 1× RTX 4090 / L40S with 12–16+ vCPUs):

```bash
bash scripts/runpod_setup.sh
bash scripts/run_pilot.sh
# After inspecting pilot curves:
bash scripts/run_full_sweep.sh
```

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
