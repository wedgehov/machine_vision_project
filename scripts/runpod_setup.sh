#!/usr/bin/env bash
set -euo pipefail

echo "=== Bootstrapping RunPod environment ==="
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo "=== Verifying PyTorch CUDA & VizDoom ==="
python -c "import torch, vizdoom; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); print('VizDoom:', vizdoom.__version__)"

echo "=== Running unit tests ==="
pytest -v
