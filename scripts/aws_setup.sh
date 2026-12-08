#!/usr/bin/env bash
set -euo pipefail

echo "=== Bootstrapping AWS EC2 GPU environment ==="
echo "Host: $(hostname) | vCPUs: $(nproc) | RAM: $(free -h | awk '/Mem:/ {print $2}')"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi

# Ensure python3-venv is available on Ubuntu AMIs
if ! python3 -m venv --help >/dev/null 2>&1; then
  echo "Installing python3-venv..."
  sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv
fi

# Use Python 3.10-3.13 (Ubuntu Deep Learning AMI usually has python3.10/3.11/3.12)
PYTHON_BIN="${PYTHON_BIN:-python3}"
"${PYTHON_BIN}" --version

"${PYTHON_BIN}" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt

echo "=== Verifying PyTorch CUDA & VizDoom ==="
python -c "
import torch, vizdoom
print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
print('VizDoom:', vizdoom.__version__)
"

echo "=== Running unit tests ==="
pytest -v

echo "=== Setup complete! Activate with: source .venv/bin/activate ==="
