#!/usr/bin/env bash
set -euo pipefail

# Prepare a RunPod pod for training. Run from the repository root:
#   bash scripts/runpod_setup.sh
# Assumes RunPod's PyTorch container (the runs in the report used
# runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04) and installs into the
# container's own Python, which already has PyTorch with CUDA.

echo "=== Preparing RunPod pod ==="
echo "Host: $(hostname) | CPUs visible: $(nproc) | RAM: $(free -h | awk '/Mem:/ {print $2}')"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "GPU: ${GPU_NAME}"

# RTX 50-series cards need a newer CUDA build of PyTorch than the container ships with
if echo "${GPU_NAME}" | grep -q "RTX 50"; then
  echo "Upgrading PyTorch for ${GPU_NAME}..."
  pip install -q --upgrade torch --index-url https://download.pytorch.org/whl/cu128
fi

pip install -q -r requirements.txt

echo "=== Checking PyTorch CUDA & VizDoom ==="
python -c "
import torch, vizdoom
print('PyTorch:', torch.__version__, '| GPU:', torch.cuda.get_device_name(0))
x = torch.randn(64, 64, device='cuda')
print('CUDA ok:', bool((x @ x).isfinite().all()), '| VizDoom:', vizdoom.__version__)
"

echo "=== Running unit tests ==="
python -m pytest -q

echo "=== Setup complete. Start runs with scripts/run_full_sweep.sh (see README). ==="
